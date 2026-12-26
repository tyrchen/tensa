//! Unified `tensa` Facade End-to-End Composition E2E Suite (`clade:VP-50`, Domain D46).
//!
//! Strictly orthogonal to `crates/tensa/tests/tensa_facade_e2e.rs`: composes full pipelines across
//! `tensa::data`, `tensa::nn`, `tensa::autograd`, `tensa::graph` (`GradScaler`, `Fp8DelayedScaler`,
//! `StepRunner`, `checkpoint`, `CpuOffloadManager`, `MemoryPlanner`, `build_fusion_plan`),
//! `tensa::optim` (`AdamW`, `Muon`, `Adafactor`, `Lion`, `RmsProp`, `Lbfgs`, `ReduceLROnPlateau`,
//! `ConstantLr`, contrastive/metric losses), and `tensa::import` (`ExportedProgram`,
//! `ImportedModule`) with Safetensors checkpoint roundtrip parity, 50-cycle zero-leak lifecycle
//! sentinels, and cross-backend CPU vs Metal training & checkpoint parity.
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods)]

use std::{
    collections::{BTreeMap, HashMap},
    sync::Arc,
};

use tensa::{
    ResourceLifecycle, Seed,
    autograd::{Conv1dConfig, Conv2dConfig, Conv3dConfig, Variable, no_grad},
    core::DType,
    cpu::CpuContext,
    data::{
        DataLoader, DataLoaderConfig, Dataset, DeterministicShuffleSampler, InMemoryDataset,
        crop_chw, horizontal_flip_chw, normalize_chw, spec_augment_mask,
    },
    graph::{
        AmpOpClass, AutocastGuard, AutocastPolicy, CpuOffloadManager, Fp8DelayedScaler, GradScaler,
        GraphBuilder, JitCompiler, MemoryPlanner, StepRunner, autocast, build_fusion_plan,
        checkpoint, current_autocast,
    },
    import::{
        AttrValue, ExportedInput, ExportedNode, ExportedParam, ExportedProgram, ImportedModule,
        NodeArg,
    },
    nn::{
        Conv2d, Conv3d, ConvTranspose1d, ConvTranspose2d, DiTBlock, Dropout, Embedding, Linear,
        Module, Parameter, RmsNorm, UNetBlock, join_prefix,
    },
    optim::{
        Adafactor, AdamW, ConstantLr, CosineAnnealingLr, Lbfgs, Lion, LrScheduler, Muon, Optimizer,
        ParamGroup, ReduceLROnPlateau, RmsProp, bce_with_logits, cosine_embedding_loss,
        cross_entropy, focal_loss, info_nce_loss, kl_div_loss, l1_loss, mse_loss,
        triplet_margin_loss,
    },
    tensor::{Device, PrimBackend, Tensor},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn cpu_dev() -> Result<Device<CpuContext>> {
    Ok(Device::new(Arc::new(CpuContext::new()))?)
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
struct RmsMlp<B: PrimBackend> {
    fc1: Linear<B>,
    norm: RmsNorm<B>,
    drop: Dropout,
    fc2: Linear<B>,
}

impl<B: PrimBackend> RmsMlp<B> {
    fn new(dev: &Device<B>, in_d: usize, hidden: usize, out_d: usize) -> Result<Self> {
        Ok(Self {
            fc1: Linear::new(dev, in_d, hidden, true)?,
            norm: RmsNorm::new(dev, hidden, 1e-5)?,
            drop: Dropout::new(0.15),
            fc2: Linear::new(dev, hidden, out_d, true)?,
        })
    }

    fn forward(&self, x: &Variable<B>) -> Result<Variable<B>> {
        let h = self.fc1.forward(x)?;
        let h = self.norm.forward(&h)?.silu()?;
        let h = self.drop.forward(&h)?;
        Ok(self.fc2.forward(&h)?)
    }
}

impl<B: PrimBackend> Module<B> for RmsMlp<B> {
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

fn make_regression_dataset(n: usize) -> Vec<(Vec<f32>, Vec<f32>)> {
    (0..n)
        .map(|i| {
            let t = (i as f32) * 0.25 - 2.0;
            let x = vec![t, (t * 0.7).sin(), (t * 0.5).cos(), t * 0.3];
            let y = vec![0.8 * x[0] - 0.5 * x[1] + 0.2, -0.4 * x[2] + 0.6 * x[3]];
            (x, y)
        })
        .collect()
}

fn build_residual_aten_program() -> ExportedProgram {
    ExportedProgram {
        format_version: 1,
        model_name: "facade_aten_residual".to_owned(),
        inputs: vec![ExportedInput {
            name: "x".to_owned(),
            shape: vec![4, 6],
            dtype: "f32".to_owned(),
        }],
        params: vec![
            ExportedParam {
                name: "rn_w".to_owned(),
                safetensors_key: Some("norm.weight".to_owned()),
                shape: vec![6],
                requires_grad: true,
            },
            ExportedParam {
                name: "w1".to_owned(),
                safetensors_key: Some("mlp.fc1.weight".to_owned()),
                shape: vec![12, 6],
                requires_grad: true,
            },
            ExportedParam {
                name: "b1".to_owned(),
                safetensors_key: Some("mlp.fc1.bias".to_owned()),
                shape: vec![12],
                requires_grad: true,
            },
            ExportedParam {
                name: "w2".to_owned(),
                safetensors_key: Some("mlp.fc2.weight".to_owned()),
                shape: vec![6, 12],
                requires_grad: true,
            },
            ExportedParam {
                name: "b2".to_owned(),
                safetensors_key: Some("mlp.fc2.bias".to_owned()),
                shape: vec![6],
                requires_grad: true,
            },
        ],
        buffers: vec![],
        nodes: vec![
            ExportedNode {
                name: "n".to_owned(),
                op: "aten.rms_norm.default".to_owned(),
                args: vec![
                    NodeArg::Node("x".to_owned()),
                    NodeArg::Node("rn_w".to_owned()),
                    NodeArg::Float(1e-5),
                ],
                attrs: BTreeMap::new(),
            },
            ExportedNode {
                name: "h1".to_owned(),
                op: "aten.linear.default".to_owned(),
                args: vec![
                    NodeArg::Node("n".to_owned()),
                    NodeArg::Node("w1".to_owned()),
                    NodeArg::Node("b1".to_owned()),
                ],
                attrs: BTreeMap::new(),
            },
            ExportedNode {
                name: "a1".to_owned(),
                op: "aten.silu.default".to_owned(),
                args: vec![NodeArg::Node("h1".to_owned())],
                attrs: BTreeMap::new(),
            },
            ExportedNode {
                name: "h2".to_owned(),
                op: "aten.linear.default".to_owned(),
                args: vec![
                    NodeArg::Node("a1".to_owned()),
                    NodeArg::Node("w2".to_owned()),
                    NodeArg::Node("b2".to_owned()),
                ],
                attrs: BTreeMap::new(),
            },
            ExportedNode {
                name: "out".to_owned(),
                op: "aten.add.Tensor".to_owned(),
                args: vec![
                    NodeArg::Node("x".to_owned()),
                    NodeArg::Node("h2".to_owned()),
                ],
                attrs: BTreeMap::new(),
            },
        ],
        outputs: vec!["out".to_owned()],
    }
}

// ============================================================================
// 1. Data -> NN -> Autograd -> GradScaler / AMP -> Optimizers -> Ckpt -> Eval
// ============================================================================

#[test]
fn test_comp_data_nn_autograd_gradscaler_adamw_ckpt_reload_eval_parity() -> Result<()> {
    let dev = cpu_dev()?;
    let dir = tempfile::tempdir()?;
    let ckpt = dir.path().join("gradscaler_adamw.safetensors");
    let ds = Arc::new(InMemoryDataset::new(make_regression_dataset(24)));

    {
        dev.manual_seed(Seed(101).0);
        let model = RmsMlp::new(&dev, 4, 12, 2)?;
        let params = model.parameters();
        let mut opt = AdamW::new(ParamGroup::split_decay_groups(params.clone(), 4e-2, 1e-3));
        let mut scaler = GradScaler::new(1024.0).with_growth_interval(4);

        let mut first_loss = 0.0_f32;
        let mut last_loss = 0.0_f32;
        let mut step = 0_u64;

        for epoch in 0..3_u64 {
            let sampler = DeterministicShuffleSampler::new(ds.len(), 31).with_epoch(epoch);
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
                    let xs: Vec<f32> = batch.iter().flat_map(|(x, _)| x.iter().copied()).collect();
                    let ys: Vec<f32> = batch.iter().flat_map(|(_, y)| y.iter().copied()).collect();
                    Ok((xs, ys, b))
                },
            );
            for item in loader {
                let (xs, ys, b) = item?;
                opt.zero_grad();
                let x = Variable::constant(Tensor::from_slice_f32(&dev, &xs, [b, 4])?);
                let y = Variable::constant(Tensor::from_slice_f32(&dev, &ys, [b, 2])?);
                let loss = autocast(AutocastPolicy::Fp16, || -> Result<Variable<CpuContext>> {
                    Ok(mse_loss(&model.forward(&x)?, &y)?)
                })?;
                let lv = loss.data().item_f32()?;
                if step == 0 {
                    first_loss = lv;
                }
                last_loss = lv;
                scaler.scale_loss(&loss)?.backward()?;
                let mut grads: Vec<Option<Tensor<CpuContext>>> =
                    params.iter().map(Parameter::grad).collect();
                let finite = scaler.unscale_and_check(&mut grads)?;
                assert!(finite, "clean step {step} must not overflow");
                for (p, g) in params.iter().zip(grads) {
                    p.var().set_grad(g);
                }
                opt.step()?;
                scaler.update(false);
                step += 1;
            }
        }
        assert!(
            scaler.scale() > 1024.0,
            "GradScaler should grow after {step} clean steps (scale={})",
            scaler.scale()
        );
        assert_eq!(scaler.skipped_steps(), 0);
        assert!(
            last_loss < first_loss * 0.5,
            "GradScaler+AdamW did not converge ({first_loss:.4} -> {last_loss:.4})"
        );

        model.set_training(false);
        let probe = Variable::constant(Tensor::from_slice_f32(
            &dev,
            &[0.5, -0.3, 0.7, -0.1, -0.4, 0.8, 0.2, 0.9],
            [2, 4],
        )?);
        let orig_eval = no_grad(|| model.forward(&probe))?.data().to_vec_f32()?;
        model.save_safetensors(&ckpt)?;

        let reloaded = RmsMlp::new(&dev, 4, 12, 2)?;
        reloaded.load_safetensors(&dev, &ckpt, true)?;
        reloaded.set_training(false);
        let eval_a = no_grad(|| reloaded.forward(&probe))?.data().to_vec_f32()?;
        let eval_b = no_grad(|| reloaded.forward(&probe))?.data().to_vec_f32()?;
        assert_eq!(eval_a, eval_b, "eval mode must be bit-exact deterministic");
        for (a, b) in orig_eval.iter().zip(&eval_a) {
            assert!((a - b).abs() < 1e-6, "reload eval mismatch: {a} vs {b}");
        }
    }
    assert_zero_leak(&dev, "comp_gradscaler_adamw")
}

#[test]
fn test_comp_gradscaler_overflow_injection_skips_step_backs_off_and_recovers() -> Result<()> {
    let dev = cpu_dev()?;
    {
        dev.manual_seed(102);
        let lin = Linear::new(&dev, 4, 2, true)?;
        let before_w = lin.weight.data().to_vec_f32()?;
        let mut opt = AdamW::new(vec![ParamGroup::new(lin.parameters(), 1e-2, 0.0)]);
        let mut scaler = GradScaler::new(2048.0).with_growth_interval(2);

        // Inject +Inf into a gradient tensor and verify unscale_and_check detects overflow.
        let mut poisoned = vec![
            Some(Tensor::from_slice_f32(
                &dev,
                &[1.0, f32::INFINITY, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [2, 4],
            )?),
            Some(Tensor::zeros(&dev, [2], DType::F32)?),
        ];
        assert!(!scaler.unscale_and_check(&mut poisoned)?);
        scaler.update(true);
        assert_eq!(scaler.skipped_steps(), 1);
        assert!((scaler.scale() - 1024.0).abs() < 1e-6);
        // Skipping optimizer step keeps weights bit-exact identical.
        assert_eq!(lin.weight.data().to_vec_f32()?, before_w);

        // Inject NaN too -> second backoff to 512.0.
        let mut nan_grads = vec![Some(Tensor::from_slice_f32(&dev, &[f32::NAN, 1.0], [2])?)];
        assert!(!scaler.unscale_and_check(&mut nan_grads)?);
        scaler.update(true);
        assert_eq!(scaler.skipped_steps(), 2);
        assert!((scaler.scale() - 512.0).abs() < 1e-6);

        // Two clean steps recover scale back to 1024.0.
        let x = Variable::constant(Tensor::ones(&dev, [2, 4], DType::F32)?);
        let y = Variable::constant(Tensor::zeros(&dev, [2, 2], DType::F32)?);
        for _ in 0..2 {
            opt.zero_grad();
            let loss = mse_loss(&lin.forward(&x)?, &y)?;
            scaler.scale_loss(&loss)?.backward()?;
            let mut gs: Vec<Option<Tensor<CpuContext>>> =
                lin.parameters().iter().map(Parameter::grad).collect();
            assert!(scaler.unscale_and_check(&mut gs)?);
            opt.step()?;
            scaler.update(false);
        }
        assert!((scaler.scale() - 1024.0).abs() < 1e-6);
        assert_ne!(lin.weight.data().to_vec_f32()?, before_w);
    }
    assert_zero_leak(&dev, "comp_gradscaler_overflow")
}

#[test]
fn test_comp_gradscaler_disabled_passthrough_matches_fp32_training_exactly() -> Result<()> {
    let dev = cpu_dev()?;
    {
        let run = |with_disabled_scaler: bool| -> Result<(Vec<f32>, Vec<f32>)> {
            dev.manual_seed(103);
            let lin = Linear::new(&dev, 6, 3, true)?;
            let params = lin.parameters();
            let mut opt = AdamW::new(vec![ParamGroup::new(params.clone(), 2e-2, 1e-4)]);
            let mut scaler = GradScaler::disabled();
            let x = Variable::constant(Tensor::randn(&dev, [8, 6])?);
            let y = Variable::constant(Tensor::randn(&dev, [8, 3])?);
            let mut losses = Vec::new();
            for _ in 0..6 {
                opt.zero_grad();
                let loss = mse_loss(&lin.forward(&x)?, &y)?;
                losses.push(loss.data().item_f32()?);
                if with_disabled_scaler {
                    assert!((scaler.scale() - 1.0).abs() < 1e-9);
                    scaler.scale_loss(&loss)?.backward()?;
                    let mut gs: Vec<Option<Tensor<CpuContext>>> =
                        params.iter().map(Parameter::grad).collect();
                    assert!(scaler.unscale_and_check(&mut gs)?);
                    scaler.update(true); // ignored when disabled
                    assert_eq!(scaler.skipped_steps(), 0);
                } else {
                    loss.backward()?;
                }
                opt.step()?;
            }
            Ok((losses, lin.weight.data().to_vec_f32()?))
        };

        let (l1, w1) = run(false)?;
        let (l2, w2) = run(true)?;
        assert_eq!(l1, l2);
        assert_eq!(w1, w2);
    }
    assert_zero_leak(&dev, "comp_gradscaler_disabled")
}

#[test]
fn test_comp_fp8_delayed_scaler_autocast_policy_composition_pipeline() -> Result<()> {
    let dev = cpu_dev()?;
    {
        dev.manual_seed(104);
        assert_eq!(
            AutocastPolicy::Fp8E4M3.target_dtype(AmpOpClass::MatrixCompute, DType::F32),
            DType::F8E4M3
        );
        assert_eq!(
            AutocastPolicy::Fp8E4M3.target_dtype(AmpOpClass::NumericSensitive, DType::F16),
            DType::F32
        );
        assert_eq!(
            AutocastPolicy::Fp8E4M3.target_dtype(AmpOpClass::Promote, DType::BF16),
            DType::BF16
        );

        let lin = Linear::new(&dev, 8, 4, true)?;
        let mut opt = AdamW::new(vec![ParamGroup::new(lin.parameters(), 3e-2, 0.0)]);
        let mut fp8 = Fp8DelayedScaler::new(3, 1);

        let x = Variable::constant(Tensor::randn(&dev, [8, 8])?);
        let y = Variable::constant(Tensor::randn(&dev, [8, 4])?);
        for _ in 0..5 {
            opt.zero_grad();
            let loss = autocast(
                AutocastPolicy::Fp8E4M3,
                || -> Result<Variable<CpuContext>> {
                    assert_eq!(current_autocast(), AutocastPolicy::Fp8E4M3);
                    let out = lin.forward(&x)?;
                    let amax = out
                        .data()
                        .to_vec_f32()?
                        .into_iter()
                        .map(f32::abs)
                        .fold(0.0_f32, f32::max);
                    fp8.observe_amax(amax);
                    assert!(fp8.scale().is_finite() && fp8.scale() > 0.0);
                    assert!((fp8.scale() * fp8.inv_scale() - 1.0).abs() < 1e-5);
                    Ok(mse_loss(&out, &y)?)
                },
            )?;
            loss.backward()?;
            opt.step()?;
        }
        // Ignore non-finite/non-positive amax safely without corrupting scale.
        let prev = fp8.scale();
        fp8.observe_amax(f32::NAN);
        fp8.observe_amax(0.0);
        fp8.observe_amax(-5.0);
        assert_eq!(fp8.scale(), prev);
    }
    assert_zero_leak(&dev, "comp_fp8_delayed")
}

#[test]
fn test_comp_muon_optimizer_with_2d_and_1d_params_ckpt_reload_parity() -> Result<()> {
    let dev = cpu_dev()?;
    let dir = tempfile::tempdir()?;
    let ckpt = dir.path().join("muon.safetensors");
    {
        dev.manual_seed(105);
        let model = RmsMlp::new(&dev, 4, 16, 2)?;
        let mut opt = Muon::new(vec![ParamGroup::new(model.parameters(), 4e-2, 1e-3)]);
        let data = make_regression_dataset(16);
        let xs: Vec<f32> = data.iter().flat_map(|(x, _)| x.iter().copied()).collect();
        let ys: Vec<f32> = data.iter().flat_map(|(_, y)| y.iter().copied()).collect();
        let x = Variable::constant(Tensor::from_slice_f32(&dev, &xs, [16, 4])?);
        let y = Variable::constant(Tensor::from_slice_f32(&dev, &ys, [16, 2])?);

        let (mut l0, mut last) = (0.0, 0.0);
        for step in 0..20 {
            opt.zero_grad();
            let loss = mse_loss(&model.forward(&x)?, &y)?;
            let lv = loss.data().item_f32()?;
            if step == 0 {
                l0 = lv;
            }
            last = lv;
            loss.backward()?;
            opt.step()?;
        }
        assert!(
            last < l0 * 0.3,
            "Muon did not converge ({l0:.4} -> {last:.4})"
        );
        model.set_training(false);
        let pred = no_grad(|| model.forward(&x))?.data().to_vec_f32()?;
        model.save_safetensors(&ckpt)?;

        let reloaded = RmsMlp::new(&dev, 4, 16, 2)?;
        reloaded.load_safetensors(&dev, &ckpt, true)?;
        reloaded.set_training(false);
        let pred2 = no_grad(|| reloaded.forward(&x))?.data().to_vec_f32()?;
        for (a, b) in pred.iter().zip(&pred2) {
            assert!((a - b).abs() < 1e-6);
        }
    }
    assert_zero_leak(&dev, "comp_muon")
}

#[test]
fn test_comp_adafactor_optimizer_factored_2d_and_1d_ckpt_reload_parity() -> Result<()> {
    let dev = cpu_dev()?;
    let dir = tempfile::tempdir()?;
    let ckpt = dir.path().join("adafactor.safetensors");
    {
        dev.manual_seed(106);
        let model = RmsMlp::new(&dev, 4, 16, 2)?;
        let mut opt = Adafactor::new(vec![ParamGroup::new(model.parameters(), 8e-2, 1e-3)]);
        let data = make_regression_dataset(16);
        let xs: Vec<f32> = data.iter().flat_map(|(x, _)| x.iter().copied()).collect();
        let ys: Vec<f32> = data.iter().flat_map(|(_, y)| y.iter().copied()).collect();
        let x = Variable::constant(Tensor::from_slice_f32(&dev, &xs, [16, 4])?);
        let y = Variable::constant(Tensor::from_slice_f32(&dev, &ys, [16, 2])?);

        let (mut l0, mut last) = (0.0, 0.0);
        for step in 0..25 {
            opt.zero_grad();
            let loss = mse_loss(&model.forward(&x)?, &y)?;
            let lv = loss.data().item_f32()?;
            if step == 0 {
                l0 = lv;
            }
            last = lv;
            loss.backward()?;
            opt.step()?;
        }
        assert!(
            last < l0 * 0.35,
            "Adafactor did not converge ({l0:.4} -> {last:.4})"
        );
        model.set_training(false);
        let pred = no_grad(|| model.forward(&x))?.data().to_vec_f32()?;
        model.save_safetensors(&ckpt)?;

        let reloaded = RmsMlp::new(&dev, 4, 16, 2)?;
        reloaded.load_safetensors(&dev, &ckpt, true)?;
        reloaded.set_training(false);
        let pred2 = no_grad(|| reloaded.forward(&x))?.data().to_vec_f32()?;
        for (a, b) in pred.iter().zip(&pred2) {
            assert!((a - b).abs() < 1e-6);
        }
    }
    assert_zero_leak(&dev, "comp_adafactor")
}

#[test]
fn test_comp_lion_optimizer_cosine_lr_ckpt_reload_parity() -> Result<()> {
    let dev = cpu_dev()?;
    let dir = tempfile::tempdir()?;
    let ckpt = dir.path().join("lion.safetensors");
    {
        dev.manual_seed(107);
        let lin = Linear::new(&dev, 6, 3, true)?;
        let sched = CosineAnnealingLr {
            base_lr: 4e-2,
            min_lr: 5e-3,
            warmup_steps: 2,
            total_steps: 20,
        };
        let mut opt = Lion::new(vec![ParamGroup::new(
            lin.parameters(),
            sched.lr_at(0),
            1e-3,
        )]);
        let x = Variable::constant(Tensor::randn(&dev, [16, 6])?);
        let y = Variable::constant(Tensor::randn(&dev, [16, 3])?);
        let (mut l0, mut last) = (0.0, 0.0);
        for step in 0..20_u64 {
            opt.set_lr(sched.lr_at(step));
            opt.zero_grad();
            let loss = mse_loss(&lin.forward(&x)?, &y)?;
            let lv = loss.data().item_f32()?;
            if step == 0 {
                l0 = lv;
            }
            last = lv;
            loss.backward()?;
            opt.step()?;
        }
        assert!(
            last < l0 * 0.4,
            "Lion did not converge ({l0:.4} -> {last:.4})"
        );
        let pred = no_grad(|| lin.forward(&x))?.data().to_vec_f32()?;
        lin.save_safetensors(&ckpt)?;
        let loaded = Linear::new(&dev, 6, 3, true)?;
        loaded.load_safetensors(&dev, &ckpt, true)?;
        assert_eq!(no_grad(|| loaded.forward(&x))?.data().to_vec_f32()?, pred);
    }
    assert_zero_leak(&dev, "comp_lion")
}

#[test]
fn test_comp_rmsprop_with_reduce_lr_on_plateau_scheduler_composition() -> Result<()> {
    let dev = cpu_dev()?;
    {
        dev.manual_seed(108);
        let lin = Linear::new(&dev, 6, 2, true)?;
        let mut sched = ReduceLROnPlateau::new(5e-2, 0.5, 1, 1e-3);
        let mut opt = RmsProp::new(
            vec![ParamGroup::new(lin.parameters(), sched.lr(), 0.0)],
            0.95,
            1e-8,
            0.5,
        );
        let x_t = Tensor::randn(&dev, [12, 6])?;
        let w_true = Tensor::randn(&dev, [2, 6])?;
        let x = Variable::constant(x_t.clone());
        let y = Variable::constant(x_t.matmul_transposed(&w_true, false, true)?);

        // Verify plateau decay triggers after > patience non-improving metrics.
        let mut plateau_probe = ReduceLROnPlateau::new(5e-2, 0.5, 1, 1e-3);
        assert!((plateau_probe.step_metric(1.0) - 5e-2).abs() < 1e-7);
        assert!((plateau_probe.step_metric(1.0) - 5e-2).abs() < 1e-7); // bad_epochs=1 == patience
        let decayed = plateau_probe.step_metric(1.0); // bad_epochs=2 > patience -> halves
        assert!((decayed - 2.5e-2).abs() < 1e-7);

        let (mut l0, mut last) = (0.0, 0.0);
        for step in 0..25 {
            opt.zero_grad();
            let loss = mse_loss(&lin.forward(&x)?, &y)?;
            let lv = loss.data().item_f32()?;
            if step == 0 {
                l0 = lv;
            }
            last = lv;
            loss.backward()?;
            opt.step()?;
            opt.set_lr(sched.step_metric(lv));
        }
        assert!(
            last < l0 * 0.3,
            "RmsProp+Plateau did not converge ({l0:.4} -> {last:.4})"
        );
    }
    assert_zero_leak(&dev, "comp_rmsprop_plateau")
}

#[test]
fn test_comp_lbfgs_second_order_quadratic_convergence_and_reload() -> Result<()> {
    let dev = cpu_dev()?;
    let dir = tempfile::tempdir()?;
    let ckpt = dir.path().join("lbfgs.safetensors");
    {
        dev.manual_seed(109);
        let lin = Linear::new(&dev, 4, 2, true)?;
        let mut lbfgs = Lbfgs::new(lin.parameters(), 1.0, 5);
        let x_t = Tensor::randn(&dev, [16, 4])?;
        let w_true = Tensor::randn(&dev, [2, 4])?;
        let x = Variable::constant(x_t.clone());
        let y = Variable::constant(x_t.matmul_transposed(&w_true, false, true)?);

        let init_loss = no_grad(|| mse_loss(&lin.forward(&x)?, &y))?
            .data()
            .item_f32()?;
        let mut final_loss = init_loss;
        for _ in 0..8 {
            final_loss = lbfgs.step_with_closure(|| {
                for p in lin.parameters() {
                    p.zero_grad();
                }
                let loss = mse_loss(&lin.forward(&x)?, &y)?;
                let lv = loss.data().item_f32()?;
                loss.backward()?;
                Ok(lv)
            })?;
        }
        assert!(
            final_loss < init_loss * 0.25,
            "LBFGS failed to converge ({init_loss:.4} -> {final_loss:.4})"
        );
        let pred = no_grad(|| lin.forward(&x))?.data().to_vec_f32()?;
        lin.save_safetensors(&ckpt)?;
        let loaded = Linear::new(&dev, 4, 2, true)?;
        loaded.load_safetensors(&dev, &ckpt, true)?;
        assert_eq!(no_grad(|| loaded.forward(&x))?.data().to_vec_f32()?, pred);
    }
    assert_zero_leak(&dev, "comp_lbfgs")
}

// ============================================================================
// 2. PyTorch ATen Core IR Import -> Train 5 Steps -> Export -> Re-import Parity
// ============================================================================

#[test]
fn test_comp_import_aten_ir_train_5_steps_export_reimport_eval_parity() -> Result<()> {
    let dev = cpu_dev()?;
    let dir = tempfile::tempdir()?;
    let ir_path = dir.path().join("residual.tensa_ir.json");
    let wt_path = dir.path().join("residual_trained.safetensors");
    {
        dev.manual_seed(201);
        let prog = build_residual_aten_program();
        std::fs::write(&ir_path, prog.to_json_pretty()?)?;
        let module = ImportedModule::from_program_random_init(&dev, prog)?;
        let mut opt = AdamW::new(vec![ParamGroup::new(module.parameters(), 4e-2, 1e-3)]);
        let x = Variable::constant(Tensor::randn(&dev, [4, 6])?);
        let target = Variable::constant(Tensor::randn(&dev, [4, 6])?);

        let (mut l0, mut l4) = (0.0, 0.0);
        for step in 0..5 {
            opt.zero_grad();
            let out = module.forward_single(&x)?;
            let loss = mse_loss(&out, &target)?;
            let lv = loss.data().item_f32()?;
            if step == 0 {
                l0 = lv;
            }
            l4 = lv;
            loss.backward()?;
            opt.step()?;
        }
        assert!(
            l4 < l0,
            "ATen IR 5-step training did not reduce loss ({l0:.4} -> {l4:.4})"
        );
        module.set_training(false);
        let expected = no_grad(|| module.forward_single(&x))?.data().to_vec_f32()?;
        module.save_weights(&wt_path)?;

        let reimported = ImportedModule::load_from_files(&dev, &ir_path, &wt_path)?;
        reimported.set_training(false);
        let actual = no_grad(|| reimported.forward_single(&x))?
            .data()
            .to_vec_f32()?;
        for (a, b) in expected.iter().zip(&actual) {
            assert!(
                (a - b).abs() < 1e-6,
                "re-import parity mismatch: {a} vs {b}"
            );
        }
    }
    assert_zero_leak(&dev, "comp_import_residual")
}

#[test]
fn test_comp_import_aten_ir_embedding_softmax_classification_train_export_reimport() -> Result<()> {
    let dev = cpu_dev()?;
    let dir = tempfile::tempdir()?;
    let ir_path = dir.path().join("emb_cls.tensa_ir.json");
    let wt_path = dir.path().join("emb_cls.safetensors");
    {
        dev.manual_seed(202);
        let prog = ExportedProgram {
            format_version: 1,
            model_name: "emb_classifier".to_owned(),
            inputs: vec![ExportedInput {
                name: "tokens".to_owned(),
                shape: vec![4, 3],
                dtype: "i32".to_owned(),
            }],
            params: vec![
                ExportedParam {
                    name: "emb_w".to_owned(),
                    safetensors_key: Some("embed.weight".to_owned()),
                    shape: vec![16, 8],
                    requires_grad: true,
                },
                ExportedParam {
                    name: "head_w".to_owned(),
                    safetensors_key: Some("head.weight".to_owned()),
                    shape: vec![3, 8],
                    requires_grad: true,
                },
                ExportedParam {
                    name: "head_b".to_owned(),
                    safetensors_key: Some("head.bias".to_owned()),
                    shape: vec![3],
                    requires_grad: true,
                },
            ],
            buffers: vec![],
            nodes: vec![
                ExportedNode {
                    name: "e".to_owned(),
                    op: "aten.embedding.default".to_owned(),
                    args: vec![
                        NodeArg::Node("emb_w".to_owned()),
                        NodeArg::Node("tokens".to_owned()),
                    ],
                    attrs: BTreeMap::new(),
                },
                ExportedNode {
                    name: "pooled".to_owned(),
                    op: "aten.mean.dim".to_owned(),
                    args: vec![
                        NodeArg::Node("e".to_owned()),
                        NodeArg::Int(1),
                        NodeArg::Bool(false),
                    ],
                    attrs: BTreeMap::new(),
                },
                ExportedNode {
                    name: "logits".to_owned(),
                    op: "aten.linear.default".to_owned(),
                    args: vec![
                        NodeArg::Node("pooled".to_owned()),
                        NodeArg::Node("head_w".to_owned()),
                        NodeArg::Node("head_b".to_owned()),
                    ],
                    attrs: BTreeMap::new(),
                },
            ],
            outputs: vec!["logits".to_owned()],
        };
        std::fs::write(&ir_path, prog.to_json_pretty()?)?;
        let module = ImportedModule::from_program_random_init(&dev, prog)?;
        let mut opt = Muon::new(vec![ParamGroup::new(module.parameters(), 5e-2, 0.0)]);

        let tok_t = Tensor::from_slice_i32(&dev, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], [4, 3])?;
        let targets = Tensor::from_slice_i32(&dev, &[0, 1, 2, 0], [4])?;
        let mut int_in = BTreeMap::new();
        int_in.insert("tokens".to_owned(), tok_t);

        let (mut l0, mut l4) = (0.0, 0.0);
        for step in 0..5 {
            opt.zero_grad();
            let logits = module.forward(&BTreeMap::new(), &int_in)?.remove(0);
            let loss = cross_entropy(&logits, &targets)?;
            let lv = loss.data().item_f32()?;
            if step == 0 {
                l0 = lv;
            }
            l4 = lv;
            loss.backward()?;
            opt.step()?;
        }
        assert!(
            l4 < l0,
            "Embedding ATen IR loss must drop ({l0:.4} -> {l4:.4})"
        );
        let orig = no_grad(|| module.forward(&BTreeMap::new(), &int_in))?
            .remove(0)
            .data()
            .to_vec_f32()?;
        module.save_weights(&wt_path)?;

        let reimp = ImportedModule::load_from_files(&dev, &ir_path, &wt_path)?;
        let got = no_grad(|| reimp.forward(&BTreeMap::new(), &int_in))?
            .remove(0)
            .data()
            .to_vec_f32()?;
        assert_eq!(orig, got);
    }
    assert_zero_leak(&dev, "comp_import_embedding")
}

#[test]
fn test_comp_import_aten_ir_conv2d_pool_flatten_linear_train_export_reimport() -> Result<()> {
    let dev = cpu_dev()?;
    let dir = tempfile::tempdir()?;
    let ir_path = dir.path().join("cnn.tensa_ir.json");
    let wt_path = dir.path().join("cnn.safetensors");
    {
        dev.manual_seed(203);
        let mut conv_attrs = BTreeMap::new();
        conv_attrs.insert("stride".to_owned(), AttrValue::IntList(vec![1, 1]));
        conv_attrs.insert("padding".to_owned(), AttrValue::IntList(vec![1, 1]));
        let prog = ExportedProgram {
            format_version: 1,
            model_name: "aten_tiny_cnn".to_owned(),
            inputs: vec![ExportedInput {
                name: "img".to_owned(),
                shape: vec![2, 2, 4, 4],
                dtype: "f32".to_owned(),
            }],
            params: vec![
                ExportedParam {
                    name: "cw".to_owned(),
                    safetensors_key: Some("conv.weight".to_owned()),
                    shape: vec![4, 2, 3, 3],
                    requires_grad: true,
                },
                ExportedParam {
                    name: "cb".to_owned(),
                    safetensors_key: Some("conv.bias".to_owned()),
                    shape: vec![4],
                    requires_grad: true,
                },
                ExportedParam {
                    name: "fw".to_owned(),
                    safetensors_key: Some("fc.weight".to_owned()),
                    shape: vec![2, 4],
                    requires_grad: true,
                },
                ExportedParam {
                    name: "fb".to_owned(),
                    safetensors_key: Some("fc.bias".to_owned()),
                    shape: vec![2],
                    requires_grad: true,
                },
            ],
            buffers: vec![],
            nodes: vec![
                ExportedNode {
                    name: "c".to_owned(),
                    op: "aten.conv2d.default".to_owned(),
                    args: vec![
                        NodeArg::Node("img".to_owned()),
                        NodeArg::Node("cw".to_owned()),
                        NodeArg::Node("cb".to_owned()),
                    ],
                    attrs: conv_attrs,
                },
                ExportedNode {
                    name: "r".to_owned(),
                    op: "aten.relu.default".to_owned(),
                    args: vec![NodeArg::Node("c".to_owned())],
                    attrs: BTreeMap::new(),
                },
                ExportedNode {
                    name: "p".to_owned(),
                    op: "aten.adaptive_avg_pool2d.default".to_owned(),
                    args: vec![NodeArg::Node("r".to_owned()), NodeArg::IntList(vec![1, 1])],
                    attrs: BTreeMap::new(),
                },
                ExportedNode {
                    name: "flat".to_owned(),
                    op: "aten.reshape.default".to_owned(),
                    args: vec![NodeArg::Node("p".to_owned()), NodeArg::IntList(vec![2, -1])],
                    attrs: BTreeMap::new(),
                },
                ExportedNode {
                    name: "out".to_owned(),
                    op: "aten.linear.default".to_owned(),
                    args: vec![
                        NodeArg::Node("flat".to_owned()),
                        NodeArg::Node("fw".to_owned()),
                        NodeArg::Node("fb".to_owned()),
                    ],
                    attrs: BTreeMap::new(),
                },
            ],
            outputs: vec!["out".to_owned()],
        };
        std::fs::write(&ir_path, prog.to_json_pretty()?)?;
        let module = ImportedModule::from_program_random_init(&dev, prog)?;
        let mut opt = Adafactor::new(vec![ParamGroup::new(module.parameters(), 8e-2, 0.0)]);
        let img = Variable::constant(Tensor::randn(&dev, [2, 2, 4, 4])?);
        let tgt = Variable::constant(Tensor::randn(&dev, [2, 2])?);

        let (mut l0, mut l4) = (0.0, 0.0);
        for step in 0..5 {
            opt.zero_grad();
            let loss = mse_loss(&module.forward_single(&img)?, &tgt)?;
            let lv = loss.data().item_f32()?;
            if step == 0 {
                l0 = lv;
            }
            l4 = lv;
            loss.backward()?;
            opt.step()?;
        }
        assert!(l4 < l0, "CNN ATen IR loss must drop ({l0:.4} -> {l4:.4})");
        let orig = no_grad(|| module.forward_single(&img))?
            .data()
            .to_vec_f32()?;
        module.save_weights(&wt_path)?;

        let reimp = ImportedModule::load_from_files(&dev, &ir_path, &wt_path)?;
        let got = no_grad(|| reimp.forward_single(&img))?
            .data()
            .to_vec_f32()?;
        assert_eq!(orig, got);
    }
    assert_zero_leak(&dev, "comp_import_cnn")
}

#[test]
fn test_comp_import_aten_ir_dropout_train_vs_eval_determinism_after_reload() -> Result<()> {
    let dev = cpu_dev()?;
    let dir = tempfile::tempdir()?;
    let ir_path = dir.path().join("drop.tensa_ir.json");
    let wt_path = dir.path().join("drop.safetensors");
    {
        dev.manual_seed(204);
        let prog = ExportedProgram {
            format_version: 1,
            model_name: "drop_net".to_owned(),
            inputs: vec![ExportedInput {
                name: "x".to_owned(),
                shape: vec![4, 16],
                dtype: "f32".to_owned(),
            }],
            params: vec![ExportedParam {
                name: "w".to_owned(),
                safetensors_key: Some("w".to_owned()),
                shape: vec![16, 16],
                requires_grad: true,
            }],
            buffers: vec![],
            nodes: vec![
                ExportedNode {
                    name: "h".to_owned(),
                    op: "aten.linear.default".to_owned(),
                    args: vec![NodeArg::Node("x".to_owned()), NodeArg::Node("w".to_owned())],
                    attrs: BTreeMap::new(),
                },
                ExportedNode {
                    name: "y".to_owned(),
                    op: "aten.dropout.default".to_owned(),
                    args: vec![NodeArg::Node("h".to_owned()), NodeArg::Float(0.5)],
                    attrs: BTreeMap::new(),
                },
            ],
            outputs: vec!["y".to_owned()],
        };
        std::fs::write(&ir_path, prog.to_json_pretty()?)?;
        let module = ImportedModule::from_program_random_init(&dev, prog)?;
        let x = Variable::constant(Tensor::ones(&dev, [4, 16], DType::F32)?);

        // In train mode, two calls with dropout=0.5 produce distinct masks.
        module.set_training(true);
        let t1 = module.forward_single(&x)?.data().to_vec_f32()?;
        let t2 = module.forward_single(&x)?.data().to_vec_f32()?;
        assert_ne!(t1, t2, "train-mode aten.dropout should be stochastic");

        module.save_weights(&wt_path)?;
        let reimp = ImportedModule::load_from_files(&dev, &ir_path, &wt_path)?;
        reimp.set_training(false);
        let e1 = no_grad(|| reimp.forward_single(&x))?.data().to_vec_f32()?;
        let e2 = no_grad(|| reimp.forward_single(&x))?.data().to_vec_f32()?;
        assert_eq!(
            e1, e2,
            "eval-mode aten.dropout must be bit-exact deterministic"
        );
    }
    assert_zero_leak(&dev, "comp_import_dropout")
}

#[test]
fn test_comp_import_aten_ir_frozen_param_and_buffer_persistence_roundtrip() -> Result<()> {
    let dev = cpu_dev()?;
    let dir = tempfile::tempdir()?;
    let ir_path = dir.path().join("frozen_buf.tensa_ir.json");
    let wt_path = dir.path().join("frozen_buf.safetensors");
    {
        dev.manual_seed(205);
        let prog = ExportedProgram {
            format_version: 1,
            model_name: "frozen_and_buf".to_owned(),
            inputs: vec![ExportedInput {
                name: "x".to_owned(),
                shape: vec![2, 4],
                dtype: "f32".to_owned(),
            }],
            params: vec![
                ExportedParam {
                    name: "frozen_w".to_owned(),
                    safetensors_key: Some("frozen.weight".to_owned()),
                    shape: vec![4, 4],
                    requires_grad: false,
                },
                ExportedParam {
                    name: "train_w".to_owned(),
                    safetensors_key: Some("train.weight".to_owned()),
                    shape: vec![4, 4],
                    requires_grad: true,
                },
            ],
            buffers: vec![ExportedParam {
                name: "shift_buf".to_owned(),
                safetensors_key: Some("shift.buffer".to_owned()),
                shape: vec![4],
                requires_grad: false,
            }],
            nodes: vec![
                ExportedNode {
                    name: "h1".to_owned(),
                    op: "aten.linear.default".to_owned(),
                    args: vec![
                        NodeArg::Node("x".to_owned()),
                        NodeArg::Node("frozen_w".to_owned()),
                    ],
                    attrs: BTreeMap::new(),
                },
                ExportedNode {
                    name: "h2".to_owned(),
                    op: "aten.linear.default".to_owned(),
                    args: vec![
                        NodeArg::Node("h1".to_owned()),
                        NodeArg::Node("train_w".to_owned()),
                    ],
                    attrs: BTreeMap::new(),
                },
                ExportedNode {
                    name: "out".to_owned(),
                    op: "aten.add.Tensor".to_owned(),
                    args: vec![
                        NodeArg::Node("h2".to_owned()),
                        NodeArg::Node("shift_buf".to_owned()),
                    ],
                    attrs: BTreeMap::new(),
                },
            ],
            outputs: vec!["out".to_owned()],
        };
        std::fs::write(&ir_path, prog.to_json_pretty()?)?;
        let mut init_weights = BTreeMap::new();
        let frozen_vals: Vec<f32> = (0..16).map(|i| (i as f32) * 0.1 + 0.5).collect();
        let train_vals: Vec<f32> = (0..16).map(|i| (i as f32) * -0.05 + 0.2).collect();
        let buf_vals = vec![0.25_f32, -0.5, 0.75, 1.0];
        init_weights.insert(
            "frozen.weight".to_owned(),
            Tensor::from_slice_f32(&dev, &frozen_vals, [4, 4])?,
        );
        init_weights.insert(
            "train.weight".to_owned(),
            Tensor::from_slice_f32(&dev, &train_vals, [4, 4])?,
        );
        init_weights.insert(
            "shift.buffer".to_owned(),
            Tensor::from_slice_f32(&dev, &buf_vals, [4])?,
        );

        let module = ImportedModule::from_program_and_weights(prog, &init_weights)?;
        let mut opt = AdamW::new(vec![ParamGroup::new(module.parameters(), 5e-2, 0.0)]);
        let x = Variable::constant(Tensor::ones(&dev, [2, 4], DType::F32)?);
        let tgt = Variable::constant(Tensor::zeros(&dev, [2, 4], DType::F32)?);
        for _ in 0..5 {
            opt.zero_grad();
            let loss = mse_loss(&module.forward_single(&x)?, &tgt)?;
            loss.backward()?;
            opt.step()?;
        }
        module.save_weights(&wt_path)?;

        let reimp = ImportedModule::load_from_files(&dev, &ir_path, &wt_path)?;
        let sd = reimp.state_dict();
        assert_eq!(sd["frozen_w"].to_vec_f32()?, frozen_vals);
        assert_eq!(sd["shift_buf"].to_vec_f32()?, buf_vals);
        assert_ne!(sd["train_w"].to_vec_f32()?, train_vals);
    }
    assert_zero_leak(&dev, "comp_import_frozen_buf")
}

// ============================================================================
// 3. Modern Architecture Blocks, Losses, Graph Remat/Offload/Fusion & Data Aug
// ============================================================================

#[test]
fn test_comp_dit_block_embedding_rmsnorm_train_ckpt_eval_parity() -> Result<()> {
    let dev = cpu_dev()?;
    let dir = tempfile::tempdir()?;
    let ckpt = dir.path().join("dit.safetensors");
    {
        dev.manual_seed(301);
        let emb = Embedding::new(&dev, 16, 8)?;
        let norm = RmsNorm::new(&dev, 8, 1e-5)?;
        let dit = DiTBlock::new(&dev, 8, 2, 16)?;
        let sched = ConstantLr {
            base_lr: 3e-2,
            warmup_steps: 2,
        };
        let mut params = emb.parameters();
        params.extend(norm.parameters());
        params.extend(dit.parameters());
        let mut opt = AdamW::new(vec![ParamGroup::new(params, sched.lr_at(0), 0.0)]);

        let tok_ids = Tensor::from_slice_i32(&dev, &[0, 1, 2, 3, 4, 5, 6, 7], [2, 4])?;
        let cond = Variable::constant(Tensor::randn(&dev, [2, 8])?);
        let tgt = Variable::constant(Tensor::randn(&dev, [2, 4, 8])?);

        let (mut l0, mut last) = (0.0, 0.0);
        for step in 0..8_u64 {
            opt.set_lr(sched.lr_at(step));
            opt.zero_grad();
            let h = norm.forward(&emb.forward(&tok_ids)?)?;
            let out = dit.forward(&h, &cond)?;
            let loss = mse_loss(&out, &tgt)?;
            let lv = loss.data().item_f32()?;
            if step == 0 {
                l0 = lv;
            }
            last = lv;
            loss.backward()?;
            opt.step()?;
        }
        assert!(
            last < l0,
            "DiTBlock loss did not drop ({l0:.4} -> {last:.4})"
        );
        let expected = no_grad(|| dit.forward(&norm.forward(&emb.forward(&tok_ids)?)?, &cond))?
            .data()
            .to_vec_f32()?;
        dit.save_safetensors(&ckpt)?;

        let dit2 = DiTBlock::new(&dev, 8, 2, 16)?;
        dit2.load_safetensors(&dev, &ckpt, true)?;
        let got = no_grad(|| dit2.forward(&norm.forward(&emb.forward(&tok_ids)?)?, &cond))?
            .data()
            .to_vec_f32()?;
        assert_eq!(expected, got);
    }
    assert_zero_leak(&dev, "comp_dit")
}

#[test]
fn test_comp_unet_block_conv_transpose2d_train_ckpt_eval_parity() -> Result<()> {
    let dev = cpu_dev()?;
    let dir = tempfile::tempdir()?;
    let ckpt = dir.path().join("unet.safetensors");
    {
        dev.manual_seed(302);
        let unet = UNetBlock::new(&dev, 2, 4, 4, 2)?;
        let up = ConvTranspose2d::new(
            &dev,
            4,
            2,
            (2, 2),
            Conv2dConfig {
                stride: (2, 2),
                padding: (0, 0),
                dilation: (1, 1),
                groups: 1,
            },
            (0, 0),
            true,
        )?;
        let mut params = unet.parameters();
        params.extend(up.parameters());
        let mut opt = AdamW::new(vec![ParamGroup::new(params, 3e-2, 0.0)]);

        let x = Variable::constant(Tensor::randn(&dev, [2, 2, 4, 4])?);
        let t_emb = Variable::constant(Tensor::randn(&dev, [2, 4])?);
        let tgt = Variable::constant(Tensor::randn(&dev, [2, 2, 8, 8])?);

        let (mut l0, mut last) = (0.0, 0.0);
        for step in 0..8 {
            opt.zero_grad();
            let out = up.forward(&unet.forward(&x, &t_emb)?)?;
            let loss = l1_loss(&out, &tgt)?;
            let lv = loss.data().item_f32()?;
            if step == 0 {
                l0 = lv;
            }
            last = lv;
            loss.backward()?;
            opt.step()?;
        }
        assert!(
            last < l0,
            "UNet+ConvTranspose2d loss did not drop ({l0:.4} -> {last:.4})"
        );
        let expected = no_grad(|| up.forward(&unet.forward(&x, &t_emb)?))?
            .data()
            .to_vec_f32()?;
        unet.save_safetensors(&ckpt)?;
        let unet2 = UNetBlock::new(&dev, 2, 4, 4, 2)?;
        unet2.load_safetensors(&dev, &ckpt, true)?;
        let got = no_grad(|| up.forward(&unet2.forward(&x, &t_emb)?))?
            .data()
            .to_vec_f32()?;
        assert_eq!(expected, got);
    }
    assert_zero_leak(&dev, "comp_unet_convt2d")
}

#[test]
fn test_comp_conv3d_and_conv_transpose1d_autograd_train_zero_leak() -> Result<()> {
    let dev = cpu_dev()?;
    {
        dev.manual_seed(303);
        let c3 = Conv3d::new(
            &dev,
            2,
            3,
            (2, 2, 2),
            Conv3dConfig {
                stride: (1, 1, 1),
                padding: (0, 0, 0),
                dilation: (1, 1, 1),
                groups: 1,
            },
            true,
        )?;
        let ct1 = ConvTranspose1d::new(
            &dev,
            3,
            1,
            3,
            Conv1dConfig {
                stride: 2,
                padding: 1,
                dilation: 1,
                groups: 1,
            },
            1,
            true,
        )?;
        let mut params = c3.parameters();
        params.extend(ct1.parameters());
        let mut opt = AdamW::new(vec![ParamGroup::new(params, 4e-2, 0.0)]);

        let x = Variable::constant(Tensor::randn(&dev, [1, 2, 3, 3, 3])?);
        let tgt = Variable::constant(Tensor::zeros(&dev, [1, 1, 16], DType::F32)?);

        let (mut l0, mut last) = (0.0, 0.0);
        for step in 0..6 {
            opt.zero_grad();
            let v3 = c3.forward(&x)?; // [1, 3, 2, 2, 2] -> numel 3*8
            let flat = v3.reshape([1, 3, 8])?;
            let wave = ct1.forward(&flat)?; // [1, 1, 16]
            let loss = mse_loss(&wave, &tgt)?;
            let lv = loss.data().item_f32()?;
            if step == 0 {
                l0 = lv;
            }
            last = lv;
            loss.backward()?;
            opt.step()?;
        }
        assert!(
            last < l0,
            "Conv3d+ConvTranspose1d failed to descend ({l0:.4} -> {last:.4})"
        );
    }
    assert_zero_leak(&dev, "comp_conv3d_ct1d")
}

#[test]
fn test_comp_contrastive_and_metric_losses_info_nce_triplet_cosine_kl_focal_bce() -> Result<()> {
    let dev = cpu_dev()?;
    {
        dev.manual_seed(304);
        let enc = Linear::new(&dev, 6, 4, true)?;
        let mut opt = AdamW::new(vec![ParamGroup::new(enc.parameters(), 3e-2, 0.0)]);

        let x_a = Variable::constant(Tensor::randn(&dev, [4, 6])?);
        let x_b = Variable::constant(Tensor::randn(&dev, [4, 6])?);
        let x_neg = Variable::constant(Tensor::randn(&dev, [4, 6])?);
        let bin_tgt = Variable::constant(Tensor::from_slice_f32(
            &dev,
            &[
                1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0,
            ],
            [4, 4],
        )?);
        let cls_tgt = Tensor::from_slice_i32(&dev, &[0, 1, 2, 3], [4])?;
        let teacher_p = Variable::constant(Tensor::from_slice_f32(
            &dev,
            &[
                0.7, 0.1, 0.1, 0.1, 0.1, 0.7, 0.1, 0.1, 0.1, 0.1, 0.7, 0.1, 0.1, 0.1, 0.1, 0.7,
            ],
            [4, 4],
        )?);
        let cos_sign = Tensor::from_slice_f32(&dev, &[1.0, 1.0, -1.0, -1.0], [4])?;

        let (mut l0, mut last) = (0.0, 0.0);
        for step in 0..8 {
            opt.zero_grad();
            let ea = enc.forward(&x_a)?;
            let eb = enc.forward(&x_b)?;
            let en = enc.forward(&x_neg)?;

            let l_bce = bce_with_logits(&ea, &bin_tgt)?;
            let l_foc = focal_loss(&ea, &cls_tgt, 2.0)?;
            let l_kl = kl_div_loss(&ea.log_softmax(-1)?, &teacher_p, 1e-6)?;
            let l_nce = info_nce_loss(&ea, &eb, 0.2)?;
            let l_tri = triplet_margin_loss(&ea, &eb, &en, 0.5)?;
            let l_cos = cosine_embedding_loss(&ea, &eb, &cos_sign, 0.2)?;

            let total = l_bce
                .add(&l_foc)?
                .add(&l_kl)?
                .add(&l_nce)?
                .add(&l_tri)?
                .add(&l_cos)?;
            let lv = total.data().item_f32()?;
            assert!(lv.is_finite(), "combined loss non-finite at step {step}");
            if step == 0 {
                l0 = lv;
            }
            last = lv;
            total.backward()?;
            opt.step()?;
        }
        assert!(
            last < l0,
            "combined metric/contrastive loss must drop ({l0:.4} -> {last:.4})"
        );
    }
    assert_zero_leak(&dev, "comp_metric_losses")
}

#[test]
fn test_comp_activation_checkpointing_remat_matches_eager_gradients_exactly() -> Result<()> {
    let dev = cpu_dev()?;
    {
        dev.manual_seed(305);
        let w1_t = Tensor::randn(&dev, [8, 6])?;
        let w2_t = Tensor::randn(&dev, [4, 8])?;
        let x_t = Tensor::randn(&dev, [4, 6])?;
        let tgt_t = Tensor::randn(&dev, [4, 4])?;

        // Eager baseline
        let w1_e = Variable::new(w1_t.clone(), true);
        let w2_e = Variable::new(w2_t.clone(), true);
        let x_e = Variable::constant(x_t.clone());
        let tgt = Variable::constant(tgt_t.clone());
        let out_e = x_e.linear(&w1_e, None)?.silu()?.linear(&w2_e, None)?;
        mse_loss(&out_e, &tgt)?.backward()?;
        let g1_e = w1_e.grad().ok_or("missing eager w1 grad")?.to_vec_f32()?;
        let g2_e = w2_e.grad().ok_or("missing eager w2 grad")?.to_vec_f32()?;

        // Checkpointed rematerialized run
        let w1_c = Variable::new(w1_t, true);
        let w2_c = Variable::new(w2_t, true);
        let x_c = Variable::constant(x_t);
        let out_c = checkpoint(&[&x_c, &w1_c, &w2_c], |ins| {
            ins[0].linear(&ins[1], None)?.silu()?.linear(&ins[2], None)
        })?;
        assert_eq!(out_e.data().to_vec_f32()?, out_c.data().to_vec_f32()?);
        mse_loss(&out_c, &tgt)?.backward()?;
        let g1_c = w1_c.grad().ok_or("missing ckpt w1 grad")?.to_vec_f32()?;
        let g2_c = w2_c.grad().ok_or("missing ckpt w2 grad")?.to_vec_f32()?;

        for (a, b) in g1_e.iter().zip(&g1_c) {
            assert!((a - b).abs() < 1e-5, "w1 grad mismatch: {a} vs {b}");
        }
        for (a, b) in g2_e.iter().zip(&g2_c) {
            assert!((a - b).abs() < 1e-5, "w2 grad mismatch: {a} vs {b}");
        }
    }
    assert_zero_leak(&dev, "comp_checkpoint_remat")
}

#[test]
fn test_comp_cpu_offload_manager_roundtrip_during_training_step() -> Result<()> {
    let dev = cpu_dev()?;
    {
        dev.manual_seed(306);
        let mgr = CpuOffloadManager::new(dev.clone());
        assert!(mgr.is_unified_memory());

        let lin = Linear::new(&dev, 6, 4, true)?;
        let w_orig = lin.weight.data().to_vec_f32()?;
        let offloaded = mgr.offload(&lin.weight.data())?;
        assert!(mgr.stats().bytes_offloaded >= 6 * 4 * 4);

        let restored = mgr.prefetch(&offloaded)?;
        assert!(mgr.stats().bytes_prefetched == mgr.stats().bytes_offloaded);
        assert_eq!(restored.to_vec_f32()?, w_orig);

        // Also test BF16 offload/prefetch dtype preservation.
        let bf_t = Tensor::randn(&dev, [4, 4])?.to_dtype(DType::BF16)?;
        let bf_vals = bf_t.to_vec_f32()?;
        let bf_off = mgr.offload(&bf_t)?;
        let bf_back = mgr.prefetch(&bf_off)?;
        assert_eq!(bf_back.dtype(), DType::BF16);
        assert_eq!(bf_back.to_vec_f32()?, bf_vals);
    }
    assert_zero_leak(&dev, "comp_offload_mgr")
}

#[test]
fn test_comp_memory_planner_liveness_and_fusion_plan_on_facade_graph() -> Result<()> {
    let dev = cpu_dev()?;
    {
        dev.manual_seed(307);
        let mut gb = GraphBuilder::new();
        let gx = gb.input(DType::F32);
        let gw = gb.input(DType::F32);
        let mm = gb.matmul(gx, gw, false, true);
        let s = gb.silu(mm);
        let aff = gb.affine(s, 1.5, -0.25);
        let graph = gb.finish(vec![aff]);

        let fusion = build_fusion_plan(&graph);
        assert!(!fusion.stages.is_empty());

        let byte_sizes: HashMap<_, usize> = graph
            .nodes()
            .iter()
            .map(|n| (n.id, 4_usize * 8_usize * 4_usize))
            .collect();
        let liveness = MemoryPlanner::plan(&fusion, &byte_sizes);
        assert!(liveness.arena_bytes > 0);
        assert!(liveness.arena_bytes <= liveness.naive_bytes);

        let compiler = JitCompiler::new(dev.clone());
        let compiled = compiler.compile(&graph)?;
        let x = Tensor::randn(&dev, [4, 6])?;
        let w = Tensor::randn(&dev, [8, 6])?;
        let jit_out = compiled.run(&[&x, &w])?.remove(0).to_vec_f32()?;
        let eager_out = Variable::constant(x)
            .linear(&Variable::constant(w), None)?
            .silu()?
            .affine(1.5, -0.25)?
            .data()
            .to_vec_f32()?;
        for (a, b) in jit_out.iter().zip(&eager_out) {
            assert!((a - b).abs() < 1e-4, "jit vs eager mismatch: {a} vs {b}");
        }
    }
    assert_zero_leak(&dev, "comp_liveness_fusion")
}

#[test]
fn test_comp_data_augmentations_crop_flip_normalize_spec_augment_into_training() -> Result<()> {
    let dev = cpu_dev()?;
    {
        dev.manual_seed(308);
        // Synthetic [C=1, H=6, W=6] images -> crop to 4x4 -> flip -> normalize -> train Conv2d.
        let raw_samples: Vec<(Vec<f32>, i32)> = (0..8)
            .map(|i| {
                let cls = i % 2;
                let base = if cls == 0 { 0.2_f32 } else { 0.8_f32 };
                let img: Vec<f32> = (0..36).map(|p| base + (p as f32) * 0.005).collect();
                (img, cls)
            })
            .collect();
        let ds = Arc::new(InMemoryDataset::new(raw_samples));
        let sampler = DeterministicShuffleSampler::new(ds.len(), 77);
        let loader = DataLoader::start(
            ds,
            &sampler,
            DataLoaderConfig {
                batch_size: 4,
                num_workers: 2,
                prefetch_factor: 1,
                drop_last: false,
            },
            |batch| {
                let b = batch.len();
                let mut imgs = Vec::with_capacity(b * 16);
                let mut ys = Vec::with_capacity(b);
                for (pix, y) in batch {
                    let mut cropped = crop_chw(&pix, 1, 6, 6, 1, 1, 4, 4);
                    horizontal_flip_chw(&mut cropped, 1, 4, 4);
                    normalize_chw(&mut cropped, &[0.5], &[0.25], 4, 4);
                    imgs.extend_from_slice(&cropped);
                    ys.push(y);
                }
                Ok((imgs, ys, b))
            },
        );

        let conv = Conv2d::new(&dev, 1, 2, (3, 3), Conv2dConfig::default(), true)?;
        let head = Linear::new(&dev, 2, 2, true)?;
        let mut params = conv.parameters();
        params.extend(head.parameters());
        let mut opt = AdamW::new(vec![ParamGroup::new(params, 5e-2, 0.0)]);

        for batch in loader {
            let (imgs, ys, b) = batch?;
            opt.zero_grad();
            let x = Variable::constant(Tensor::from_slice_f32(&dev, &imgs, [b, 1, 4, 4])?);
            let y = Tensor::from_slice_i32(&dev, &ys, [b])?;
            let h = conv
                .forward(&x)?
                .relu()?
                .mean_dim(-1, false)?
                .mean_dim(-1, false)?;
            let loss = cross_entropy(&head.forward(&h)?, &y)?;
            assert!(loss.data().item_f32()?.is_finite());
            loss.backward()?;
            opt.step()?;
        }

        // Also exercise SpecAugment masking invariants.
        let mut spec = vec![1.0_f32; 8 * 6];
        spec_augment_mask(&mut spec, 8, 6, (2, 2), (1, 2));
        for t in 2..4 {
            for f in 0..6 {
                assert_eq!(spec[t * 6 + f], 0.0);
            }
        }
        for t in 0..8 {
            for f in 1..3 {
                assert_eq!(spec[t * 6 + f], 0.0);
            }
        }
        assert_eq!(spec[0], 1.0);
    }
    assert_zero_leak(&dev, "comp_augment_training")
}

#[test]
fn test_comp_partial_non_strict_safetensors_reload_and_param_group_freezing() -> Result<()> {
    let dev = cpu_dev()?;
    let dir = tempfile::tempdir()?;
    let ckpt = dir.path().join("trunk.safetensors");
    {
        dev.manual_seed(309);
        let trunk = Linear::new(&dev, 4, 8, true)?;
        let trunk_w = trunk.weight.data().to_vec_f32()?;
        trunk.save_safetensors(&ckpt)?;

        // Load trunk into a larger model via non-strict loading, freeze trunk, train only head.
        #[derive(Debug)]
        struct ExtendedNet<B: PrimBackend> {
            weight: Parameter<B>,
            bias: Parameter<B>,
            head: Linear<B>,
        }
        impl<B: PrimBackend> Module<B> for ExtendedNet<B> {
            fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
                out.insert(join_prefix(prefix, "weight"), self.weight.clone());
                out.insert(join_prefix(prefix, "bias"), self.bias.clone());
                self.head
                    .named_parameters(&join_prefix(prefix, "head"), out);
            }
        }

        let ext = ExtendedNet {
            weight: Parameter::new(Tensor::zeros(&dev, [8, 4], DType::F32)?),
            bias: Parameter::new(Tensor::zeros(&dev, [8], DType::F32)?),
            head: Linear::new(&dev, 8, 2, true)?,
        };
        // Strict load must reject missing head keys; non-strict must succeed.
        assert!(ext.load_safetensors(&dev, &ckpt, true).is_err());
        ext.load_safetensors(&dev, &ckpt, false)?;
        assert_eq!(ext.weight.data().to_vec_f32()?, trunk_w);

        ext.weight.set_requires_grad(false);
        ext.bias.set_requires_grad(false);
        let mut opt = AdamW::new(vec![ParamGroup::new(ext.parameters(), 5e-2, 0.0)]);
        let head_before = ext.head.weight.data().to_vec_f32()?;
        let x = Variable::constant(Tensor::randn(&dev, [8, 4])?);
        let y = Variable::constant(Tensor::randn(&dev, [8, 2])?);

        for _ in 0..8 {
            opt.zero_grad();
            let h = x.linear(&ext.weight.var(), Some(&ext.bias.var()))?.relu()?;
            let loss = mse_loss(&ext.head.forward(&h)?, &y)?;
            loss.backward()?;
            opt.step()?;
        }
        assert_eq!(ext.weight.data().to_vec_f32()?, trunk_w);
        assert_ne!(ext.head.weight.data().to_vec_f32()?, head_before);
    }
    assert_zero_leak(&dev, "comp_non_strict_freeze")
}

#[test]
fn test_comp_nested_autocast_guards_and_no_grad_raii_unwind_safety() -> Result<()> {
    let dev = cpu_dev()?;
    {
        assert_eq!(current_autocast(), AutocastPolicy::Off);
        let err_res: Result<()> = {
            let _g1 = AutocastGuard::enter(AutocastPolicy::Bf16);
            assert_eq!(current_autocast(), AutocastPolicy::Bf16);
            {
                let _g2 = AutocastGuard::enter(AutocastPolicy::Fp16);
                assert_eq!(current_autocast(), AutocastPolicy::Fp16);
                {
                    let _g3 = AutocastGuard::enter(AutocastPolicy::Fp8E4M3);
                    assert_eq!(current_autocast(), AutocastPolicy::Fp8E4M3);
                    Err("simulated mid-step error".into())
                }
            }
        };
        assert!(err_res.is_err());
        // All 3 guards must have unwound back to Off.
        assert_eq!(current_autocast(), AutocastPolicy::Off);

        // Verify no_grad suppresses tape creation and restores grad tracking on exit.
        let p = Parameter::new(Tensor::ones(&dev, [2, 2], DType::F32)?);
        let detached_out = no_grad(|| p.var().mul_scalar(3.0))?;
        assert!(!detached_out.requires_grad());
        let live_out = p.var().mul_scalar(3.0)?;
        assert!(live_out.requires_grad());
        live_out.sum_all()?.backward()?;
        assert_eq!(
            p.grad().ok_or("missing restored grad")?.to_vec_f32()?,
            vec![3.0, 3.0, 3.0, 3.0]
        );
    }
    assert_zero_leak(&dev, "comp_raii_guards")
}

#[test]
fn test_comp_step_runner_and_telemetry_capture_over_training_loop() -> Result<()> {
    let dev = cpu_dev()?;
    {
        dev.manual_seed(310);
        let lin = Linear::new(&dev, 6, 3, true)?;
        let weight_p = lin.weight.clone();
        let bias_p = lin.bias.clone().ok_or("missing bias")?;
        let params = vec![weight_p.clone(), bias_p.clone()];
        let mut opt = AdamW::new(vec![ParamGroup::new(params.clone(), 4e-2, 0.0)]);
        let mut runner = StepRunner::new(dev.clone(), AutocastPolicy::Fp16, Some(1.0))
            .with_scaler(GradScaler::new(512.0).with_growth_interval(4));

        let x_t = Tensor::randn(&dev, [8, 6])?;
        let w_true = Tensor::randn(&dev, [3, 6])?;
        let x = Variable::constant(x_t.clone());
        let y = Variable::constant(x_t.matmul_transposed(&w_true, false, true)?);
        let mut losses = Vec::new();
        for _ in 0..8 {
            let w_var = weight_p.var();
            let b_var = bias_p.var();
            let refs = [&w_var, &b_var];
            let tel = runner.run_step(
                &refs,
                || {
                    let h = x.linear(&w_var, Some(&b_var))?;
                    h.mse_loss(&y)
                },
                |grads| {
                    for (p, g) in params.iter().zip(grads) {
                        p.var().set_grad(g.clone());
                    }
                    opt.step()
                        .map_err(|e| tensa::graph::GraphError::InvalidGraph(e.to_string()))?;
                    Ok(())
                },
            )?;
            assert!(!tel.skipped_overflow);
            assert!(tel.peak_live_bytes > 0);
            assert!(tel.grad_norm.is_finite());
            losses.push(tel.loss);
        }
        assert!(losses[7] < losses[0]);
        assert!(runner.scaler().scale() >= 1024.0);
    }
    assert_zero_leak(&dev, "comp_step_runner")
}

// ============================================================================
// 4. 50-Cycle Full Train/Eval/Drop Zero-Leak Lifecycle Sentinel (CPU)
// ============================================================================

fn run_50_cycle_zero_leak_sentinel<B: PrimBackend>(dev: &Device<B>, label: &str) -> Result<()> {
    let dir = tempfile::tempdir()?;
    let ckpt = dir.path().join("sentinel50.safetensors");
    for cycle in 0..50_u64 {
        {
            dev.manual_seed(5000 + cycle);
            let model = RmsMlp::new(dev, 4, 6, 2)?;
            let x = Variable::constant(Tensor::randn(dev, [4, 4])?);
            let y = Variable::constant(Tensor::randn(dev, [4, 2])?);

            match cycle % 3 {
                0 => {
                    let mut opt = AdamW::new(vec![ParamGroup::new(model.parameters(), 2e-2, 1e-3)]);
                    let mut scaler = GradScaler::new(256.0);
                    opt.zero_grad();
                    let loss = mse_loss(&model.forward(&x)?, &y)?;
                    scaler.scale_loss(&loss)?.backward()?;
                    let mut gs: Vec<Option<Tensor<B>>> =
                        model.parameters().iter().map(Parameter::grad).collect();
                    assert!(scaler.unscale_and_check(&mut gs)?);
                    opt.step()?;
                    scaler.update(false);
                }
                1 => {
                    let mut opt = Muon::new(vec![ParamGroup::new(model.parameters(), 2e-2, 0.0)]);
                    opt.zero_grad();
                    mse_loss(&model.forward(&x)?, &y)?.backward()?;
                    opt.step()?;
                }
                _ => {
                    let mut opt =
                        Adafactor::new(vec![ParamGroup::new(model.parameters(), 5e-2, 0.0)]);
                    opt.zero_grad();
                    mse_loss(&model.forward(&x)?, &y)?.backward()?;
                    opt.step()?;
                }
            }

            if cycle % 10 == 0 {
                model.save_safetensors(&ckpt)?;
                let fresh = RmsMlp::new(dev, 4, 6, 2)?;
                fresh.load_safetensors(dev, &ckpt, true)?;
                fresh.set_training(false);
                let _ = no_grad(|| fresh.forward(&x))?.data().to_vec_f32()?;
            } else {
                model.set_training(false);
                let _ = no_grad(|| model.forward(&x))?.data().to_vec_f32()?;
            }
        }
        assert_zero_leak(dev, &format!("{label}_cycle_{cycle}"))?;
    }
    Ok(())
}

#[test]
fn test_comp_50_cycle_full_train_eval_drop_zero_leak_sentinel_cpu() -> Result<()> {
    let dev = cpu_dev()?;
    run_50_cycle_zero_leak_sentinel(&dev, "sentinel50_cpu")
}

// ============================================================================
// 5. Apple Metal Composition & Cross-Backend Parity (strictly macOS, !cuda)
// ============================================================================

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use super::*;

    fn metal_dev() -> Result<Device<tensa::metal::MetalContext>> {
        Ok(Device::new(Arc::new(tensa::metal::MetalContext::new()?))?)
    }

    #[test]
    fn test_comp_50_cycle_full_train_eval_drop_zero_leak_sentinel_metal() -> Result<()> {
        let dev = metal_dev()?;
        run_50_cycle_zero_leak_sentinel(&dev, "sentinel50_metal")
    }

    #[test]
    fn test_comp_cross_backend_cpu_vs_metal_train_step_and_ckpt_roundtrip_parity() -> Result<()> {
        let cdev = cpu_dev()?;
        let mdev = metal_dev()?;
        let dir = tempfile::tempdir()?;
        let init_ckpt = dir.path().join("init.safetensors");
        let metal_trained_ckpt = dir.path().join("metal_trained.safetensors");

        let x_host: Vec<f32> = (0..8 * 4).map(|i| ((i as f32) * 0.21).sin()).collect();
        let y_host: Vec<f32> = (0..8 * 2).map(|i| ((i as f32) * 0.37).cos()).collect();

        // Save identical initial weights from CPU.
        {
            cdev.manual_seed(6001);
            let init_m = RmsMlp::new(&cdev, 4, 8, 2)?;
            init_m.save_safetensors(&init_ckpt)?;
        }

        // Train 5 steps on CPU (eval dropout disabled for deterministic parity).
        let cpu_eval: Vec<f32>;
        let cpu_w: Vec<f32>;
        {
            let m = RmsMlp::new(&cdev, 4, 8, 2)?;
            m.load_safetensors(&cdev, &init_ckpt, true)?;
            m.set_training(false);
            let mut opt = AdamW::new(vec![ParamGroup::new(m.parameters(), 2e-2, 1e-3)]);
            let x = Variable::constant(Tensor::from_slice_f32(&cdev, &x_host, [8, 4])?);
            let y = Variable::constant(Tensor::from_slice_f32(&cdev, &y_host, [8, 2])?);
            for _ in 0..5 {
                opt.zero_grad();
                let loss = mse_loss(&m.forward(&x)?, &y)?;
                loss.backward()?;
                opt.step()?;
            }
            cpu_eval = no_grad(|| m.forward(&x))?.data().to_vec_f32()?;
            cpu_w = m.fc2.weight.data().to_vec_f32()?;
        }

        // Train 5 identical steps on Metal and save checkpoint.
        {
            let m = RmsMlp::new(&mdev, 4, 8, 2)?;
            m.load_safetensors(&mdev, &init_ckpt, true)?;
            m.set_training(false);
            let mut opt = AdamW::new(vec![ParamGroup::new(m.parameters(), 2e-2, 1e-3)]);
            let x = Variable::constant(Tensor::from_slice_f32(&mdev, &x_host, [8, 4])?);
            let y = Variable::constant(Tensor::from_slice_f32(&mdev, &y_host, [8, 2])?);
            for _ in 0..5 {
                opt.zero_grad();
                let loss = mse_loss(&m.forward(&x)?, &y)?;
                loss.backward()?;
                opt.step()?;
            }
            m.save_safetensors(&metal_trained_ckpt)?;
        }

        // Reload Metal-trained checkpoint onto CPU and verify weights + eval logits parity.
        {
            let reloaded = RmsMlp::new(&cdev, 4, 8, 2)?;
            reloaded.load_safetensors(&cdev, &metal_trained_ckpt, true)?;
            reloaded.set_training(false);
            let x = Variable::constant(Tensor::from_slice_f32(&cdev, &x_host, [8, 4])?);
            let metal_eval = no_grad(|| reloaded.forward(&x))?.data().to_vec_f32()?;
            let metal_w = reloaded.fc2.weight.data().to_vec_f32()?;

            for (a, b) in cpu_w.iter().zip(&metal_w) {
                assert!(
                    (a - b).abs() < 2e-4,
                    "CPU vs Metal weight mismatch: {a} vs {b}"
                );
            }
            for (a, b) in cpu_eval.iter().zip(&metal_eval) {
                assert!(
                    (a - b).abs() < 2e-4,
                    "CPU vs Metal eval mismatch: {a} vs {b}"
                );
            }
        }

        assert_zero_leak(&cdev, "cross_train_cpu")?;
        assert_zero_leak(&mdev, "cross_train_metal")
    }

    #[test]
    fn test_comp_cross_backend_cpu_vs_metal_muon_and_adafactor_parity() -> Result<()> {
        let cdev = cpu_dev()?;
        let mdev = metal_dev()?;
        let dir = tempfile::tempdir()?;
        let init_ckpt = dir.path().join("opt_init.safetensors");

        let x_host: Vec<f32> = (0..6 * 4).map(|i| ((i as f32) * 0.19).sin()).collect();
        let y_host: Vec<f32> = (0..6 * 4).map(|i| ((i as f32) * 0.29).cos()).collect();

        {
            cdev.manual_seed(6002);
            let lin = Linear::new(&cdev, 4, 4, true)?;
            lin.save_safetensors(&init_ckpt)?;
        }

        for use_muon in [true, false] {
            let cpu_w = {
                let lin = Linear::new(&cdev, 4, 4, true)?;
                lin.load_safetensors(&cdev, &init_ckpt, true)?;
                let x = Variable::constant(Tensor::from_slice_f32(&cdev, &x_host, [6, 4])?);
                let y = Variable::constant(Tensor::from_slice_f32(&cdev, &y_host, [6, 4])?);
                if use_muon {
                    let mut opt = Muon::new(vec![ParamGroup::new(lin.parameters(), 2e-2, 0.0)]);
                    for _ in 0..3 {
                        opt.zero_grad();
                        mse_loss(&lin.forward(&x)?, &y)?.backward()?;
                        opt.step()?;
                    }
                } else {
                    let mut opt =
                        Adafactor::new(vec![ParamGroup::new(lin.parameters(), 3e-2, 0.0)]);
                    for _ in 0..3 {
                        opt.zero_grad();
                        mse_loss(&lin.forward(&x)?, &y)?.backward()?;
                        opt.step()?;
                    }
                }
                lin.weight.data().to_vec_f32()?
            };

            let metal_w = {
                let lin = Linear::new(&mdev, 4, 4, true)?;
                lin.load_safetensors(&mdev, &init_ckpt, true)?;
                let x = Variable::constant(Tensor::from_slice_f32(&mdev, &x_host, [6, 4])?);
                let y = Variable::constant(Tensor::from_slice_f32(&mdev, &y_host, [6, 4])?);
                if use_muon {
                    let mut opt = Muon::new(vec![ParamGroup::new(lin.parameters(), 2e-2, 0.0)]);
                    for _ in 0..3 {
                        opt.zero_grad();
                        mse_loss(&lin.forward(&x)?, &y)?.backward()?;
                        opt.step()?;
                    }
                } else {
                    let mut opt =
                        Adafactor::new(vec![ParamGroup::new(lin.parameters(), 3e-2, 0.0)]);
                    for _ in 0..3 {
                        opt.zero_grad();
                        mse_loss(&lin.forward(&x)?, &y)?.backward()?;
                        opt.step()?;
                    }
                }
                lin.weight.data().to_vec_f32()?
            };

            for (a, b) in cpu_w.iter().zip(&metal_w) {
                assert!(
                    (a - b).abs() < 5e-4,
                    "use_muon={use_muon} CPU vs Metal mismatch: {a} vs {b}"
                );
            }
        }

        assert_zero_leak(&cdev, "cross_opt_cpu")?;
        assert_zero_leak(&mdev, "cross_opt_metal")
    }

    #[test]
    fn test_comp_cross_backend_cpu_vs_metal_imported_aten_ir_train_and_export_parity() -> Result<()>
    {
        let cdev = cpu_dev()?;
        let mdev = metal_dev()?;
        let dir = tempfile::tempdir()?;
        let ir_path = dir.path().join("cross.tensa_ir.json");
        let init_wt = dir.path().join("cross_init.safetensors");
        let metal_wt = dir.path().join("cross_metal.safetensors");

        let prog = build_residual_aten_program();
        std::fs::write(&ir_path, prog.to_json_pretty()?)?;
        let x_host: Vec<f32> = (0..4 * 6).map(|i| ((i as f32) * 0.17).sin()).collect();
        let y_host: Vec<f32> = (0..4 * 6).map(|i| ((i as f32) * 0.23).cos()).collect();

        {
            cdev.manual_seed(6003);
            let m = ImportedModule::from_program_random_init(&cdev, prog)?;
            m.save_weights(&init_wt)?;
        }

        let cpu_out = {
            let m = ImportedModule::load_from_files(&cdev, &ir_path, &init_wt)?;
            let mut opt = AdamW::new(vec![ParamGroup::new(m.parameters(), 3e-2, 0.0)]);
            let x = Variable::constant(Tensor::from_slice_f32(&cdev, &x_host, [4, 6])?);
            let y = Variable::constant(Tensor::from_slice_f32(&cdev, &y_host, [4, 6])?);
            for _ in 0..5 {
                opt.zero_grad();
                mse_loss(&m.forward_single(&x)?, &y)?.backward()?;
                opt.step()?;
            }
            no_grad(|| m.forward_single(&x))?.data().to_vec_f32()?
        };

        {
            let m = ImportedModule::load_from_files(&mdev, &ir_path, &init_wt)?;
            let mut opt = AdamW::new(vec![ParamGroup::new(m.parameters(), 3e-2, 0.0)]);
            let x = Variable::constant(Tensor::from_slice_f32(&mdev, &x_host, [4, 6])?);
            let y = Variable::constant(Tensor::from_slice_f32(&mdev, &y_host, [4, 6])?);
            for _ in 0..5 {
                opt.zero_grad();
                mse_loss(&m.forward_single(&x)?, &y)?.backward()?;
                opt.step()?;
            }
            m.save_weights(&metal_wt)?;
        }

        {
            let reimp = ImportedModule::load_from_files(&cdev, &ir_path, &metal_wt)?;
            let x = Variable::constant(Tensor::from_slice_f32(&cdev, &x_host, [4, 6])?);
            let metal_reimp_out = no_grad(|| reimp.forward_single(&x))?.data().to_vec_f32()?;
            for (a, b) in cpu_out.iter().zip(&metal_reimp_out) {
                assert!(
                    (a - b).abs() < 3e-4,
                    "ATen IR CPU vs Metal parity mismatch: {a} vs {b}"
                );
            }
        }

        assert_zero_leak(&cdev, "cross_aten_cpu")?;
        assert_zero_leak(&mdev, "cross_aten_metal")
    }
}

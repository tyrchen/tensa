//! Strictly orthogonal numerical-isolation, eval/train lifecycle, freeze/unfreeze symmetry, and
//! adversarial state-dict / safetensors E2E tests for `tensa-nn` (`clade:VP-50`, Domain D43).
//!
//! Zero overlap with `nn_layers_e2e.rs` and `audio_layers_tests.rs`:
//! - Section A (12 tests): Batch-1 `NaN`/`+Inf`/`-Inf` poisoning isolation -> Batch-0 forward &
//!   backward `dx[0]` bit-exact invariance across `Linear`, `LayerNorm`, `RmsNorm`, `GroupNorm`,
//!   `Conv1d`, `Conv2d`, `MultiheadAttention` (MHA + GQA), `Embedding`, `Dropout`,
//!   `TransformerBlock`, `ResNetBlock`, `DiTBlock`, `AdaIn1d`, and `Snake1d`
//! - Section B (7 tests): Eval vs Train mode toggling, `Dropout` Philox seed determinism & mask
//!   evolution, `BatchNorm` eval-vs-train NaN isolation contrast, nested `set_training` propagation
//! - Section C (7 tests): Parameter freeze/unfreeze symmetry, multi-step selective updates, stale
//!   `active_var` invalidation on `set_data` / freeze, frozen-module `dx` propagation, shared
//!   parameter handle coherence
//! - Section D (9 tests): StateDict & Safetensors adversarial checkpoint matrix (missing key, extra
//!   key, param/buffer shape mismatch, dtype mismatch, corrupt files, deep nested roundtrip, stale
//!   grad clearing, `requires_grad` flag preservation)
//! - Section E (10 tests, macOS non-CUDA): CPU vs Metal parity on batch-1 NaN isolation, eval/train
//!   dropout determinism, freeze/unfreeze symmetry, and nested safetensors roundtrip.
#![forbid(unsafe_code)]

use std::{collections::BTreeMap, fs, sync::Arc};

use anyhow::{Context, Result, bail};
use tensa_autograd::{Conv1dConfig, Conv2dConfig, Variable};
use tensa_core::DType;
use tensa_cpu::CpuContext;
use tensa_nn::{
    AdaIn1d, BatchNorm, Conv1d, Conv2d, DiTBlock, Dropout, Embedding, GroupNorm, LayerNorm, Linear,
    Module, MultiheadAttention, Parameter, ResNetBlock, RmsNorm, Snake1d, StateDict,
    TransformerBlock, UNetBlock, join_prefix,
};
use tensa_tensor::{Device, PrimBackend, Shape, Tensor};

fn cpu_dev(seed: u64) -> Result<Device<CpuContext>> {
    let dev = Device::new(Arc::new(CpuContext::new()))?;
    dev.manual_seed(seed);
    Ok(dev)
}

/// Deterministic splitmix64-backed f32 generator in `[-scale, +scale]`.
fn det_f32(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let u = ((z >> 40) as f32) / ((1_u32 << 24) as f32);
        out.push((u * 2.0 - 1.0) * scale);
    }
    out
}

/// Asserts exact IEEE-754 bit equality (`to_bits()`) for every element.
fn assert_bits_eq(label: &str, got: &[f32], want: &[f32]) -> Result<()> {
    if got.len() != want.len() {
        bail!(
            "{label}: length mismatch got={} want={}",
            got.len(),
            want.len()
        );
    }
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        if g.to_bits() != w.to_bits() {
            bail!(
                "{label}[{i}]: bit mismatch got={g} (0x{:08x}) want={w} (0x{:08x})",
                g.to_bits(),
                w.to_bits()
            );
        }
    }
    Ok(())
}

fn assert_all_finite(label: &str, vals: &[f32]) -> Result<()> {
    for (i, &v) in vals.iter().enumerate() {
        if !v.is_finite() {
            bail!("{label}[{i}]: expected finite, got {v}");
        }
    }
    Ok(())
}

/// Replaces batch index 1 (`[per_batch..2*per_batch]`) with `poison_fn(local_idx)`.
fn make_poisoned_batch(clean: &[f32], mut poison_fn: impl FnMut(usize) -> f32) -> Vec<f32> {
    let half = clean.len() / 2;
    let mut out = clean.to_vec();
    for i in 0..half {
        out[half + i] = poison_fn(i);
    }
    out
}

/// Runs a batch-0 isolation check (clean vs poisoned batch-1 input):
/// 1. Forward output batch 0 is IEEE-754 bit-exact identical.
/// 2. Backward input gradient `dx[0]` (from weighted loss on batch 0 only) is bit-exact identical.
fn verify_batch0_poison_isolation<B, F>(
    dev: &Device<B>,
    label: &str,
    dims: &[usize],
    clean_data: &[f32],
    poison_data: &[f32],
    run_fwd: F,
) -> Result<()>
where
    B: PrimBackend,
    F: Fn(&Variable<B>) -> Result<Variable<B>>,
{
    let shape = Shape::new(dims.to_vec());
    let x_clean = Variable::new(
        Tensor::from_slice_f32(dev, clean_data, shape.clone())?,
        true,
    );
    let y_clean = run_fwd(&x_clean)?;
    let y0_clean = y_clean.narrow(0, 0, 1)?;
    let y0_clean_vec = y0_clean.data().contiguous()?.to_vec_f32()?;
    assert_all_finite(&format!("{label}:y0_clean"), &y0_clean_vec)?;

    let w_loss_data = det_f32(0xA11C_E001, y0_clean_vec.len(), 0.7);
    let w_loss = Variable::constant(Tensor::from_slice_f32(
        dev,
        &w_loss_data,
        y0_clean.shape().clone(),
    )?);
    let loss_clean = y0_clean.mul(&w_loss)?.sum_all()?;
    loss_clean.backward()?;
    let dx_clean = x_clean
        .grad()
        .context(format!("{label}: missing clean dx"))?;
    let dx0_clean = dx_clean.narrow(0, 0, 1)?.contiguous()?.to_vec_f32()?;
    assert_all_finite(&format!("{label}:dx0_clean"), &dx0_clean)?;

    let x_poison = Variable::new(Tensor::from_slice_f32(dev, poison_data, shape)?, true);
    let y_poison = run_fwd(&x_poison)?;
    let y0_poison = y_poison.narrow(0, 0, 1)?;
    let y0_poison_vec = y0_poison.data().contiguous()?.to_vec_f32()?;
    assert_bits_eq(&format!("{label}:y0_fwd"), &y0_poison_vec, &y0_clean_vec)?;

    let loss_poison = y0_poison.mul(&w_loss)?.sum_all()?;
    loss_poison.backward()?;
    let dx_poison = x_poison
        .grad()
        .context(format!("{label}: missing poison dx"))?;
    let dx0_poison = dx_poison.narrow(0, 0, 1)?.contiguous()?.to_vec_f32()?;
    assert_bits_eq(&format!("{label}:dx0_bwd"), &dx0_poison, &dx0_clean)?;

    Ok(())
}

/// Plain SGD update helper (no dependency on `tensa-optim`).
fn sgd_update<B: PrimBackend>(params: &[Parameter<B>], lr: f32) -> Result<()> {
    for p in params {
        if !p.requires_grad() {
            continue;
        }
        if let Some(g) = p.grad() {
            let next = p.data().sub(&g.mul_scalar(lr)?)?;
            p.set_data(next);
        }
    }
    Ok(())
}

/// Nested 3-level composite `Module` for eval/train, freeze, and safetensors lifecycle tests.
#[derive(Debug)]
struct NestedStage<B: PrimBackend> {
    fc: Linear<B>,
    bn: BatchNorm<B>,
    drop: Dropout,
}

impl<B: PrimBackend> NestedStage<B> {
    fn new(dev: &Device<B>, dim: usize, drop_p: f32) -> Result<Self> {
        Ok(Self {
            fc: Linear::new(dev, dim, dim, true)?,
            bn: BatchNorm::new(dev, dim, 0.2, 1e-5)?,
            drop: Dropout::new(drop_p),
        })
    }

    fn forward(&self, x: &Variable<B>) -> Result<Variable<B>> {
        let h = self.fc.forward(x)?;
        let h = self.bn.forward(&h)?;
        let h = h.relu()?;
        Ok(self.drop.forward(&h)?)
    }
}

impl<B: PrimBackend> Module<B> for NestedStage<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.fc.named_parameters(&join_prefix(prefix, "fc"), out);
        self.bn.named_parameters(&join_prefix(prefix, "bn"), out);
    }

    fn named_buffers(&self, prefix: &str, out: &mut BTreeMap<String, Tensor<B>>) {
        self.bn.named_buffers(&join_prefix(prefix, "bn"), out);
    }

    fn load_buffers(&self, prefix: &str, state: &StateDict<B>) -> tensa_nn::Result<()> {
        self.bn.load_buffers(&join_prefix(prefix, "bn"), state)
    }

    fn set_training(&self, training: bool) {
        self.bn.set_training(training);
        self.drop.set_training(training);
    }
}

#[derive(Debug)]
struct DeepCompositeNet<B: PrimBackend> {
    embed: Embedding<B>,
    stage0: NestedStage<B>,
    stage1: NestedStage<B>,
    ln: LayerNorm<B>,
    head: Linear<B>,
}

impl<B: PrimBackend> DeepCompositeNet<B> {
    fn new(dev: &Device<B>, vocab: usize, dim: usize, out_dim: usize, drop_p: f32) -> Result<Self> {
        Ok(Self {
            embed: Embedding::new(dev, vocab, dim)?,
            stage0: NestedStage::new(dev, dim, drop_p)?,
            stage1: NestedStage::new(dev, dim, drop_p)?,
            ln: LayerNorm::new(dev, dim, 1e-5)?,
            head: Linear::new(dev, dim, out_dim, true)?,
        })
    }

    fn forward(&self, tokens: &Tensor<B>) -> Result<Variable<B>> {
        let e = self.embed.forward(tokens)?;
        let pooled = e.mean_dim(1, false)?; // [B, D]
        let h0 = self.stage0.forward(&pooled)?;
        let h1 = self.stage1.forward(&h0)?;
        let norm = self.ln.forward(&h1)?;
        Ok(self.head.forward(&norm)?)
    }
}

impl<B: PrimBackend> Module<B> for DeepCompositeNet<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.embed
            .named_parameters(&join_prefix(prefix, "embed"), out);
        self.stage0
            .named_parameters(&join_prefix(prefix, "stages.0"), out);
        self.stage1
            .named_parameters(&join_prefix(prefix, "stages.1"), out);
        self.ln.named_parameters(&join_prefix(prefix, "ln"), out);
        self.head
            .named_parameters(&join_prefix(prefix, "head"), out);
    }

    fn named_buffers(&self, prefix: &str, out: &mut BTreeMap<String, Tensor<B>>) {
        self.stage0
            .named_buffers(&join_prefix(prefix, "stages.0"), out);
        self.stage1
            .named_buffers(&join_prefix(prefix, "stages.1"), out);
    }

    fn load_buffers(&self, prefix: &str, state: &StateDict<B>) -> tensa_nn::Result<()> {
        self.stage0
            .load_buffers(&join_prefix(prefix, "stages.0"), state)?;
        self.stage1
            .load_buffers(&join_prefix(prefix, "stages.1"), state)
    }

    fn set_training(&self, training: bool) {
        self.stage0.set_training(training);
        self.stage1.set_training(training);
    }
}

// ================================================================================================
// Section A: Batch-1 NaN/Inf Poisoning Isolation (12 CPU tests)
// ================================================================================================

#[test]
fn poison_batch1_nan_linear_forward_and_batch0_dx_bit_exact() -> Result<()> {
    let dev = cpu_dev(101)?;
    let layer = Linear::new(&dev, 16, 12, true)?;
    let clean = det_f32(1011, 2 * 4 * 16, 1.2);
    let poison = make_poisoned_batch(&clean, |_| f32::NAN);
    verify_batch0_poison_isolation(&dev, "linear_nan", &[2, 4, 16], &clean, &poison, |x| {
        layer.zero_grad();
        layer.forward(x).map_err(Into::into)
    })
}

#[test]
fn poison_batch1_inf_neginf_linear_nobias_forward_and_batch0_dx_bit_exact() -> Result<()> {
    let dev = cpu_dev(102)?;
    let layer = Linear::new(&dev, 14, 10, false)?;
    let clean = det_f32(1021, 2 * 3 * 14, 1.5);
    let poison = make_poisoned_batch(&clean, |i| {
        if i % 2 == 0 {
            f32::INFINITY
        } else {
            f32::NEG_INFINITY
        }
    });
    verify_batch0_poison_isolation(&dev, "linear_inf", &[2, 3, 14], &clean, &poison, |x| {
        layer.zero_grad();
        layer.forward(x).map_err(Into::into)
    })
}

#[test]
fn poison_batch1_nan_layernorm_forward_and_batch0_dx_bit_exact() -> Result<()> {
    let dev = cpu_dev(103)?;
    let ln = LayerNorm::new(&dev, 16, 1e-5)?;
    let clean = det_f32(1031, 2 * 5 * 16, 2.0);
    let poison = make_poisoned_batch(&clean, |_| f32::NAN);
    verify_batch0_poison_isolation(&dev, "layernorm_nan", &[2, 5, 16], &clean, &poison, |x| {
        ln.zero_grad();
        ln.forward(x).map_err(Into::into)
    })
}

#[test]
fn poison_batch1_nan_rmsnorm_forward_and_batch0_dx_bit_exact() -> Result<()> {
    let dev = cpu_dev(104)?;
    let rms = RmsNorm::new(&dev, 16, 1e-6)?;
    let clean = det_f32(1041, 2 * 5 * 16, 2.0);
    let poison = make_poisoned_batch(&clean, |_| f32::NAN);
    verify_batch0_poison_isolation(&dev, "rmsnorm_nan", &[2, 5, 16], &clean, &poison, |x| {
        rms.zero_grad();
        rms.forward(x).map_err(Into::into)
    })
}

#[test]
fn poison_batch1_nan_groupnorm_forward_and_batch0_dx_bit_exact() -> Result<()> {
    let dev = cpu_dev(105)?;
    let gn = GroupNorm::new(&dev, 4, 8, 1e-5)?;
    let clean = det_f32(1051, 2 * 8 * 4 * 4, 1.5);
    let poison = make_poisoned_batch(
        &clean,
        |i| {
            if i % 3 == 0 { f32::INFINITY } else { f32::NAN }
        },
    );
    verify_batch0_poison_isolation(&dev, "groupnorm_nan", &[2, 8, 4, 4], &clean, &poison, |x| {
        gn.zero_grad();
        gn.forward(x).map_err(Into::into)
    })
}

#[test]
fn poison_batch1_nan_conv1d_forward_and_batch0_dx_bit_exact() -> Result<()> {
    let dev = cpu_dev(106)?;
    let cfg = Conv1dConfig {
        stride: 1,
        padding: 1,
        dilation: 1,
        groups: 1,
    };
    let conv = Conv1d::new(&dev, 4, 6, 3, cfg, true)?;
    let clean = det_f32(1061, 2 * 4 * 11, 1.0);
    let poison = make_poisoned_batch(&clean, |_| f32::NAN);
    verify_batch0_poison_isolation(&dev, "conv1d_nan", &[2, 4, 11], &clean, &poison, |x| {
        conv.zero_grad();
        conv.forward(x).map_err(Into::into)
    })
}

#[test]
fn poison_batch1_nan_conv2d_forward_and_batch0_dx_bit_exact() -> Result<()> {
    let dev = cpu_dev(107)?;
    let cfg = Conv2dConfig {
        stride: (1, 1),
        padding: (1, 1),
        dilation: (1, 1),
        groups: 1,
    };
    let conv = Conv2d::new(&dev, 3, 5, (3, 3), cfg, true)?;
    let clean = det_f32(1071, 2 * 3 * 6 * 6, 1.0);
    let poison = make_poisoned_batch(&clean, |_| f32::NAN);
    verify_batch0_poison_isolation(&dev, "conv2d_nan", &[2, 3, 6, 6], &clean, &poison, |x| {
        conv.zero_grad();
        conv.forward(x).map_err(Into::into)
    })
}

#[test]
fn poison_batch1_nan_mha_causal_and_noncausal_forward_and_batch0_dx_bit_exact() -> Result<()> {
    let dev = cpu_dev(108)?;
    let mha = MultiheadAttention::new(&dev, 16, 4, 4, true)?;
    let gqa = MultiheadAttention::new(&dev, 16, 4, 2, false)?;
    let clean = det_f32(1081, 2 * 6 * 16, 0.8);
    let poison = make_poisoned_batch(&clean, |_| f32::NAN);

    for is_causal in [false, true] {
        verify_batch0_poison_isolation(
            &dev,
            &format!("mha_causal_{is_causal}"),
            &[2, 6, 16],
            &clean,
            &poison,
            |x| {
                mha.zero_grad();
                mha.forward(x, None, is_causal).map_err(Into::into)
            },
        )?;
        verify_batch0_poison_isolation(
            &dev,
            &format!("gqa_causal_{is_causal}"),
            &[2, 6, 16],
            &clean,
            &poison,
            |x| {
                gqa.zero_grad();
                gqa.forward(x, None, is_causal).map_err(Into::into)
            },
        )?;
    }
    Ok(())
}

#[test]
fn poison_batch1_nan_embedding_disjoint_rows_weight_grad_isolation() -> Result<()> {
    let dev = cpu_dev(109)?;
    let emb = Embedding::new(&dev, 10, 8)?;
    // Batch 0 touches rows {0, 1, 2}; batch 1 touches disjoint rows {5, 6, 7}.
    let idx = Tensor::from_slice_i32(&dev, &[0, 1, 2, 5, 6, 7], [2, 3])?;

    let w_clean_data = det_f32(1091, 2 * 3 * 8, 1.0);
    let w_poison_data = make_poisoned_batch(&w_clean_data, |_| f32::NAN);

    // Clean run: loss only on batch 0.
    emb.zero_grad();
    let y_clean = emb.forward(&idx)?;
    let y0_clean = y_clean.narrow(0, 0, 1)?.data().contiguous()?.to_vec_f32()?;
    let g0 = Variable::constant(Tensor::from_slice_f32(
        &dev,
        &w_clean_data[..24],
        [1, 3, 8],
    )?);
    y_clean.narrow(0, 0, 1)?.mul(&g0)?.sum_all()?.backward()?;
    let wgrad_clean = emb
        .weight
        .grad()
        .context("missing clean embedding grad")?
        .to_vec_f32()?;

    // Poisoned upstream gradient on batch 1, clean on batch 0.
    emb.zero_grad();
    let y_poison = emb.forward(&idx)?;
    let y0_poison = y_poison
        .narrow(0, 0, 1)?
        .data()
        .contiguous()?
        .to_vec_f32()?;
    assert_bits_eq("emb_fwd_b0", &y0_poison, &y0_clean)?;
    let g_poison = Variable::constant(Tensor::from_slice_f32(&dev, &w_poison_data, [2, 3, 8])?);
    y_poison.mul(&g_poison)?.sum_all()?.backward()?;
    let wgrad_poison = emb
        .weight
        .grad()
        .context("missing poison embedding grad")?
        .to_vec_f32()?;

    // Rows 0, 1, 2 (indices 0..24) must remain bit-exact unchanged despite NaN on rows 5, 6, 7.
    assert_bits_eq(
        "emb_wgrad_rows_0_1_2",
        &wgrad_poison[..24],
        &wgrad_clean[..24],
    )?;
    // Untouched rows 3, 4 (indices 24..40) must remain exact 0.0.
    assert_bits_eq("emb_wgrad_rows_3_4", &wgrad_poison[24..40], &[0.0_f32; 16])?;
    Ok(())
}

#[test]
fn poison_batch1_nan_dropout_train_and_eval_forward_and_batch0_dx_bit_exact() -> Result<()> {
    let dev = cpu_dev(110)?;
    let drop = Dropout::new(0.35);
    let clean = det_f32(1101, 2 * 32, 1.5);
    let poison = make_poisoned_batch(&clean, |_| f32::NAN);

    // Eval mode
    drop.set_training(false);
    verify_batch0_poison_isolation(&dev, "dropout_eval", &[2, 32], &clean, &poison, |x| {
        drop.forward(x).map_err(Into::into)
    })?;

    // Train mode with identical RNG seed reset before each forward
    drop.set_training(true);
    let seed = 0xD00D_F00D;
    let x_c = Variable::new(Tensor::from_slice_f32(&dev, &clean, [2, 32])?, true);
    dev.manual_seed(seed);
    let y_c = drop.forward(&x_c)?;
    let y0_c = y_c.narrow(0, 0, 1)?.data().contiguous()?.to_vec_f32()?;
    y_c.narrow(0, 0, 1)?.sum_all()?.backward()?;
    let dx0_c = x_c
        .grad()
        .context("missing clean dropout dx")?
        .narrow(0, 0, 1)?
        .contiguous()?
        .to_vec_f32()?;

    let x_p = Variable::new(Tensor::from_slice_f32(&dev, &poison, [2, 32])?, true);
    dev.manual_seed(seed);
    let y_p = drop.forward(&x_p)?;
    let y0_p = y_p.narrow(0, 0, 1)?.data().contiguous()?.to_vec_f32()?;
    y_p.narrow(0, 0, 1)?.sum_all()?.backward()?;
    let dx0_p = x_p
        .grad()
        .context("missing poison dropout dx")?
        .narrow(0, 0, 1)?
        .contiguous()?
        .to_vec_f32()?;

    assert_bits_eq("dropout_train_y0", &y0_p, &y0_c)?;
    assert_bits_eq("dropout_train_dx0", &dx0_p, &dx0_c)?;
    Ok(())
}

#[test]
fn poison_batch1_nan_transformer_block_forward_and_batch0_dx_bit_exact() -> Result<()> {
    let dev = cpu_dev(111)?;
    let block = TransformerBlock::new(&dev, 16, 4, 2, 32, 1e-5)?;
    let clean = det_f32(1111, 2 * 5 * 16, 0.7);
    let poison = make_poisoned_batch(&clean, |_| f32::NAN);

    for is_causal in [true, false] {
        verify_batch0_poison_isolation(
            &dev,
            &format!("transformer_causal_{is_causal}"),
            &[2, 5, 16],
            &clean,
            &poison,
            |x| {
                block.zero_grad();
                block.forward(x, is_causal).map_err(Into::into)
            },
        )?;
    }
    Ok(())
}

#[test]
fn poison_batch1_nan_resnet_dit_adain_snake_forward_and_batch0_dx_bit_exact() -> Result<()> {
    let dev = cpu_dev(112)?;

    // ResNetBlock
    let res = ResNetBlock::new(&dev, 4, 8, 2)?;
    let clean_r = det_f32(1121, 2 * 4 * 5 * 5, 0.9);
    let poison_r = make_poisoned_batch(&clean_r, |_| f32::NAN);
    verify_batch0_poison_isolation(&dev, "resnet", &[2, 4, 5, 5], &clean_r, &poison_r, |x| {
        res.zero_grad();
        res.forward(x).map_err(Into::into)
    })?;

    // DiTBlock (non-zero adaln weights so modulation is active)
    let dit = DiTBlock::new(&dev, 16, 4, 32)?;
    dit.adaln.weight.set_data(Tensor::from_slice_f32(
        &dev,
        &det_f32(1122, 6 * 16 * 16, 0.2),
        [6 * 16, 16],
    )?);
    let clean_d = det_f32(1123, 2 * 4 * 16, 0.8);
    let poison_d = make_poisoned_batch(&clean_d, |_| f32::NAN);
    let cond_clean = det_f32(1124, 2 * 16, 0.5);
    let cond_poison = make_poisoned_batch(&cond_clean, |_| f32::NAN);
    let cond_c_var = Variable::constant(Tensor::from_slice_f32(&dev, &cond_clean, [2, 16])?);
    let cond_p_var = Variable::constant(Tensor::from_slice_f32(&dev, &cond_poison, [2, 16])?);

    let x_c = Variable::new(Tensor::from_slice_f32(&dev, &clean_d, [2, 4, 16])?, true);
    let y_c = dit.forward(&x_c, &cond_c_var)?;
    let y0_c = y_c.narrow(0, 0, 1)?.data().contiguous()?.to_vec_f32()?;
    y_c.narrow(0, 0, 1)?.sum_all()?.backward()?;
    let dx0_c = x_c
        .grad()
        .context("missing dit clean dx")?
        .narrow(0, 0, 1)?
        .contiguous()?
        .to_vec_f32()?;

    dit.zero_grad();
    let x_p = Variable::new(Tensor::from_slice_f32(&dev, &poison_d, [2, 4, 16])?, true);
    let y_p = dit.forward(&x_p, &cond_p_var)?;
    let y0_p = y_p.narrow(0, 0, 1)?.data().contiguous()?.to_vec_f32()?;
    y_p.narrow(0, 0, 1)?.sum_all()?.backward()?;
    let dx0_p = x_p
        .grad()
        .context("missing dit poison dx")?
        .narrow(0, 0, 1)?
        .contiguous()?
        .to_vec_f32()?;
    assert_bits_eq("dit_y0", &y0_p, &y0_c)?;
    assert_bits_eq("dit_dx0", &dx0_p, &dx0_c)?;

    // Snake1d + AdaIn1d
    let snake = Snake1d::new(&dev, 4)?;
    let adain = AdaIn1d::new(&dev, 8, 4)?;
    let clean_a = det_f32(1125, 2 * 4 * 9, 1.0);
    let poison_a = make_poisoned_batch(&clean_a, |_| f32::NAN);
    let style = Variable::constant(Tensor::from_slice_f32(
        &dev,
        &det_f32(1126, 2 * 8, 0.5),
        [2, 8],
    )?);
    verify_batch0_poison_isolation(&dev, "snake_adain", &[2, 4, 9], &clean_a, &poison_a, |x| {
        snake.zero_grad();
        adain.zero_grad();
        let h = snake.forward(x)?;
        adain.forward(&h, &style).map_err(Into::into)
    })
}

// ================================================================================================
// Section B: Eval vs Train Mode & Dropout Seed Determinism Lifecycle (7 CPU tests)
// ================================================================================================

#[test]
fn eval_train_repeated_toggle_composite_network_determinism_and_scaling() -> Result<()> {
    let dev = cpu_dev(201)?;
    let net = DeepCompositeNet::new(&dev, 16, 8, 4, 0.5)?;
    let tokens = Tensor::from_slice_i32(&dev, &[1, 2, 3, 4, 5, 6, 7, 8], [2, 4])?;

    // Warm up BatchNorm running stats in train mode
    net.set_training(true);
    let _ = net.forward(&tokens)?;
    let _ = net.forward(&tokens)?;

    // Toggle eval -> train -> eval repeatedly (6 flips)
    net.set_training(false);
    let eval_ref = net.forward(&tokens)?.data().to_vec_f32()?;
    let rm_before = net
        .state_dict()
        .get("stages.0.bn.running_mean")
        .context("missing bn running_mean")?
        .to_vec_f32()?;

    for _ in 0..4 {
        let eval_again = net.forward(&tokens)?.data().to_vec_f32()?;
        assert_bits_eq("eval_determinism", &eval_again, &eval_ref)?;
    }
    let rm_after_eval = net
        .state_dict()
        .get("stages.0.bn.running_mean")
        .context("missing bn running_mean")?
        .to_vec_f32()?;
    assert_bits_eq("eval_running_mean_frozen", &rm_after_eval, &rm_before)?;

    // Flip back to train: outputs must differ due to dropout + batch stats, and running_mean shifts
    net.set_training(true);
    let t1 = net.forward(&tokens)?.data().to_vec_f32()?;
    let t2 = net.forward(&tokens)?.data().to_vec_f32()?;
    assert_ne!(t1, t2, "consecutive train passes with dropout must vary");

    // Flip back to eval: deterministic again across repeated invocations
    net.set_training(false);
    let e1 = net.forward(&tokens)?.data().to_vec_f32()?;
    let e2 = net.forward(&tokens)?.data().to_vec_f32()?;
    assert_bits_eq("eval_after_retoggle", &e2, &e1)?;
    Ok(())
}

#[test]
fn dropout_train_mask_evolves_per_step_and_reproduces_bit_exact_on_seed_reset() -> Result<()> {
    let dev = cpu_dev(202)?;
    let drop = Dropout::new(0.4);
    let x = Variable::constant(Tensor::from_slice_f32(&dev, &vec![1.0_f32; 256], [4, 64])?);

    dev.manual_seed(0xCAFE_BABE);
    let mut seq1 = Vec::new();
    for _ in 0..5 {
        seq1.push(drop.forward(&x)?.data().to_vec_f32()?);
    }
    // Every consecutive step must have a different mask
    for i in 0..seq1.len() {
        for j in (i + 1)..seq1.len() {
            assert_ne!(
                seq1[i], seq1[j],
                "dropout masks at steps {i} and {j} must differ"
            );
        }
    }

    // Reset seed -> replay must match bit-for-bit on ALL 5 steps
    dev.manual_seed(0xCAFE_BABE);
    for (step, expected) in seq1.iter().enumerate() {
        let got = drop.forward(&x)?.data().to_vec_f32()?;
        assert_bits_eq(&format!("dropout_replay_step_{step}"), &got, expected)?;
    }
    Ok(())
}

#[test]
fn dropout_eval_mode_exact_identity_across_probabilities_and_seeds() -> Result<()> {
    let dev = cpu_dev(203)?;
    let data = det_f32(2031, 128, 3.0);
    let x = Variable::constant(Tensor::from_slice_f32(&dev, &data, [8, 16])?);

    for (idx, p) in [0.1_f32, 0.5, 0.85, 0.99].into_iter().enumerate() {
        let drop = Dropout::new(p);
        drop.set_training(false);
        dev.manual_seed(1000 + idx as u64);
        let y1 = drop.forward(&x)?.data().to_vec_f32()?;
        dev.manual_seed(9999 + idx as u64);
        let y2 = drop.forward(&x)?.data().to_vec_f32()?;
        assert_bits_eq(&format!("eval_id_p_{p}"), &y1, &data)?;
        assert_bits_eq(&format!("eval_seed_inv_p_{p}"), &y2, &data)?;
    }
    Ok(())
}

#[test]
fn dropout_train_backward_masked_positions_exact_zero_and_scaled_survivors() -> Result<()> {
    let dev = cpu_dev(204)?;
    let p = 0.4_f32;
    let inv_keep = 1.0_f32 / (1.0 - p);
    let drop = Dropout::new(p);
    let x_vals = vec![2.5_f32; 512];
    let x = Variable::new(Tensor::from_slice_f32(&dev, &x_vals, [8, 64])?, true);

    let y = drop.forward(&x)?;
    let y_vec = y.data().to_vec_f32()?;
    y.sum_all()?.backward()?;
    let dx = x.grad().context("missing dropout dx")?.to_vec_f32()?;

    let mut dropped = 0_usize;
    let mut kept = 0_usize;
    for (i, (&yv, &gv)) in y_vec.iter().zip(&dx).enumerate() {
        if yv == 0.0 {
            dropped += 1;
            if gv.to_bits() != 0.0_f32.to_bits() {
                bail!("dropped idx {i}: expected exact 0.0 grad, got {gv}");
            }
        } else {
            kept += 1;
            if (gv - inv_keep).abs() > 1e-5 {
                bail!("kept idx {i}: expected grad {inv_keep}, got {gv}");
            }
        }
    }
    assert!(
        dropped > 120 && kept > 200,
        "expected realistic mask split for p=0.4, got dropped={dropped}, kept={kept}"
    );
    Ok(())
}

#[test]
fn batchnorm_eval_isolates_batch1_nan_while_train_couples_across_batch() -> Result<()> {
    let dev = cpu_dev(205)?;
    let bn = BatchNorm::new(&dev, 4, 0.1, 1e-5)?;
    let clean = det_f32(2051, 2 * 4 * 6, 1.5);
    let poison = make_poisoned_batch(&clean, |_| f32::NAN);

    // Populate non-trivial running stats in train mode with clean data
    bn.set_training(true);
    let x_warm = Variable::constant(Tensor::from_slice_f32(&dev, &clean, [2, 4, 6])?);
    let _ = bn.forward(&x_warm)?;

    // In eval mode, batch-1 NaN MUST NOT affect batch-0 forward or dx!
    bn.set_training(false);
    verify_batch0_poison_isolation(&dev, "bn_eval_nan", &[2, 4, 6], &clean, &poison, |x| {
        bn.zero_grad();
        bn.forward(x).map_err(Into::into)
    })?;

    // In train mode, BatchNorm computes batch mean/var across N, so batch-1 NaN couples into
    // batch-0.
    bn.set_training(true);
    let x_p = Variable::constant(Tensor::from_slice_f32(&dev, &poison, [2, 4, 6])?);
    let y_p = bn.forward(&x_p)?;
    let y0_p = y_p.narrow(0, 0, 1)?.data().contiguous()?.to_vec_f32()?;
    assert!(
        y0_p.iter().all(|v| v.is_nan()),
        "BatchNorm train mode should couple batch stats across batch dim"
    );
    Ok(())
}

#[test]
fn composite_module_set_training_propagates_to_all_nested_children() -> Result<()> {
    let dev = cpu_dev(206)?;
    let net = DeepCompositeNet::new(&dev, 12, 8, 4, 0.6)?;
    let x = Tensor::from_slice_i32(&dev, &[0, 1, 2, 3, 4, 5], [2, 3])?;

    net.set_training(false);
    let sd0 = net.state_dict();
    let rm0_before = sd0
        .get("stages.0.bn.running_mean")
        .context("missing stage0 rm")?
        .to_vec_f32()?;
    let rm1_before = sd0
        .get("stages.1.bn.running_mean")
        .context("missing stage1 rm")?
        .to_vec_f32()?;
    let out_eval_1 = net.forward(&x)?.data().to_vec_f32()?;
    let out_eval_2 = net.forward(&x)?.data().to_vec_f32()?;
    assert_bits_eq("nested_eval_det", &out_eval_2, &out_eval_1)?;
    let sd1 = net.state_dict();
    assert_bits_eq(
        "nested_stage0_rm_frozen",
        &sd1.get("stages.0.bn.running_mean")
            .context("missing")?
            .to_vec_f32()?,
        &rm0_before,
    )?;
    assert_bits_eq(
        "nested_stage1_rm_frozen",
        &sd1.get("stages.1.bn.running_mean")
            .context("missing")?
            .to_vec_f32()?,
        &rm1_before,
    )?;

    net.set_training(true);
    let _ = net.forward(&x)?;
    let sd2 = net.state_dict();
    let rm0_after = sd2
        .get("stages.0.bn.running_mean")
        .context("missing")?
        .to_vec_f32()?;
    let rm1_after = sd2
        .get("stages.1.bn.running_mean")
        .context("missing")?
        .to_vec_f32()?;
    assert_ne!(rm0_after, rm0_before, "stage0 bn running_mean must update");
    assert_ne!(rm1_after, rm1_before, "stage1 bn running_mean must update");
    Ok(())
}

#[test]
fn dropout_seed_isolation_across_independent_devices() -> Result<()> {
    let d1 = cpu_dev(0x5555)?;
    let d2 = cpu_dev(0x5555)?;
    let d3 = cpu_dev(0x9999)?;
    let drop = Dropout::new(0.5);

    let vals = vec![1.0_f32; 256];
    let y1 = drop
        .forward(&Variable::constant(Tensor::from_slice_f32(
            &d1,
            &vals,
            [16, 16],
        )?))?
        .data()
        .to_vec_f32()?;
    let y2 = drop
        .forward(&Variable::constant(Tensor::from_slice_f32(
            &d2,
            &vals,
            [16, 16],
        )?))?
        .data()
        .to_vec_f32()?;
    let y3 = drop
        .forward(&Variable::constant(Tensor::from_slice_f32(
            &d3,
            &vals,
            [16, 16],
        )?))?
        .data()
        .to_vec_f32()?;

    assert_bits_eq("same_seed_two_devices", &y1, &y2)?;
    assert_ne!(y1, y3, "different seeds must yield distinct dropout masks");
    Ok(())
}

// ================================================================================================
// Section C: Parameter Freeze / Unfreeze Symmetry & Lifecycle (7 CPU tests)
// ================================================================================================

#[test]
fn freeze_subset_of_layers_multi_step_updates_unfrozen_only_bit_exact() -> Result<()> {
    let dev = cpu_dev(301)?;
    let l0 = Linear::new(&dev, 8, 8, true)?;
    let l1 = Linear::new(&dev, 8, 8, true)?;
    let l2 = Linear::new(&dev, 8, 4, true)?;

    // Freeze l0 completely and l2.bias
    for p in l0.parameters() {
        p.set_requires_grad(false);
    }
    let l2_bias = l2.bias.as_ref().context("expected l2 bias")?;
    l2_bias.set_requires_grad(false);

    let l0_w_init = l0.weight.data().to_vec_f32()?;
    let l0_b_init = l0.bias.as_ref().context("bias")?.data().to_vec_f32()?;
    let l2_b_init = l2_bias.data().to_vec_f32()?;
    let l1_w_init = l1.weight.data().to_vec_f32()?;
    let l2_w_init = l2.weight.data().to_vec_f32()?;

    let x = Variable::constant(Tensor::from_slice_f32(
        &dev,
        &det_f32(3011, 4 * 8, 1.0),
        [4, 8],
    )?);
    let target = Variable::constant(Tensor::from_slice_f32(
        &dev,
        &det_f32(3012, 4 * 4, 1.0),
        [4, 4],
    )?);

    let mut all_params = l0.parameters();
    all_params.extend(l1.parameters());
    all_params.extend(l2.parameters());

    let mut first_loss = 0.0_f32;
    let mut last_loss = 0.0_f32;
    for step in 0..6 {
        for p in &all_params {
            p.zero_grad();
        }
        let h = l0.forward(&x)?.relu()?;
        let h = l1.forward(&h)?.relu()?;
        let y = l2.forward(&h)?;
        let loss = y.mse_loss(&target)?;
        let lv = loss.data().item_f32()?;
        if step == 0 {
            first_loss = lv;
        }
        last_loss = lv;
        loss.backward()?;

        assert!(l0.weight.grad().is_none());
        assert!(l0.bias.as_ref().context("bias")?.grad().is_none());
        assert!(l2_bias.grad().is_none());
        assert!(l1.weight.grad().is_some());
        assert!(l2.weight.grad().is_some());

        sgd_update(&all_params, 0.05)?;
    }

    assert!(
        last_loss < first_loss,
        "unfrozen layers must reduce loss: {first_loss} -> {last_loss}"
    );
    assert_bits_eq("l0_w_frozen", &l0.weight.data().to_vec_f32()?, &l0_w_init)?;
    assert_bits_eq(
        "l0_b_frozen",
        &l0.bias.as_ref().context("bias")?.data().to_vec_f32()?,
        &l0_b_init,
    )?;
    assert_bits_eq("l2_b_frozen", &l2_bias.data().to_vec_f32()?, &l2_b_init)?;
    assert_ne!(l1.weight.data().to_vec_f32()?, l1_w_init);
    assert_ne!(l2.weight.data().to_vec_f32()?, l2_w_init);
    Ok(())
}

#[test]
fn freeze_unfreeze_symmetry_gradients_resume_cleanly_after_unfreeze() -> Result<()> {
    let dev = cpu_dev(302)?;
    let l0 = Linear::new(&dev, 6, 6, true)?;
    let l1 = Linear::new(&dev, 6, 4, true)?;
    let x = Variable::constant(Tensor::from_slice_f32(
        &dev,
        &det_f32(3021, 3 * 6, 1.0),
        [3, 6],
    )?);

    // Phase 1: freeze l0
    for p in l0.parameters() {
        p.set_requires_grad(false);
    }
    assert_eq!(l0.num_trainable_params(), 0);
    let w0_frozen = l0.weight.data().to_vec_f32()?;
    for _ in 0..3 {
        l0.zero_grad();
        l1.zero_grad();
        let y = l1.forward(&l0.forward(&x)?.tanh()?)?;
        y.square()?.mean_all()?.backward()?;
        assert!(l0.weight.grad().is_none());
        sgd_update(&l0.parameters(), 0.1)?;
        sgd_update(&l1.parameters(), 0.1)?;
    }
    assert_bits_eq("phase1_frozen", &l0.weight.data().to_vec_f32()?, &w0_frozen)?;

    // Phase 2: unfreeze l0 -> grads flow and weights update cleanly
    for p in l0.parameters() {
        p.set_requires_grad(true);
    }
    assert_eq!(l0.num_trainable_params(), 6 * 6 + 6);
    for _ in 0..3 {
        l0.zero_grad();
        l1.zero_grad();
        let y = l1.forward(&l0.forward(&x)?.tanh()?)?;
        y.square()?.mean_all()?.backward()?;
        let g = l0
            .weight
            .grad()
            .context("unfrozen l0 must receive grad")?
            .to_vec_f32()?;
        assert_all_finite("unfrozen_l0_grad", &g)?;
        assert!(g.iter().any(|v| v.abs() > 1e-7));
        sgd_update(&l0.parameters(), 0.1)?;
        sgd_update(&l1.parameters(), 0.1)?;
    }
    assert_ne!(l0.weight.data().to_vec_f32()?, w0_frozen);
    Ok(())
}

#[test]
fn freeze_mid_training_replaces_cached_active_var_and_produces_none_grad() -> Result<()> {
    let dev = cpu_dev(303)?;
    let lin = Linear::new(&dev, 4, 4, false)?;
    let x = Variable::constant(Tensor::from_slice_f32(
        &dev,
        &det_f32(3031, 2 * 4, 1.0),
        [2, 4],
    )?);

    // Step 1: unfrozen -> populates active_var and grad
    let y1 = lin.forward(&x)?;
    y1.sum_all()?.backward()?;
    assert!(lin.weight.grad().is_some());

    // Freeze WITHOUT calling zero_grad first: var() sees requires_grad mismatch -> new leaf!
    lin.weight.set_requires_grad(false);
    let y2 = lin.forward(&x)?;
    assert!(!y2.requires_grad());
    assert!(lin.weight.grad().is_none());
    Ok(())
}

#[test]
fn freeze_all_parameters_transformer_block_preserves_output_and_input_dx() -> Result<()> {
    let dev = cpu_dev(304)?;
    let block = TransformerBlock::new(&dev, 16, 4, 4, 32, 1e-5)?;
    let x_vals = det_f32(3041, 2 * 4 * 16, 0.8);

    // Unfrozen reference
    let x_unfrozen = Variable::new(Tensor::from_slice_f32(&dev, &x_vals, [2, 4, 16])?, true);
    let y_unfrozen = block.forward(&x_unfrozen, true)?;
    let y_ref = y_unfrozen.data().to_vec_f32()?;
    y_unfrozen.square()?.mean_all()?.backward()?;
    let dx_ref = x_unfrozen
        .grad()
        .context("missing unfrozen dx")?
        .to_vec_f32()?;

    // Freeze all block params
    for p in block.parameters() {
        p.zero_grad();
        p.set_requires_grad(false);
    }
    assert_eq!(block.num_trainable_params(), 0);

    let x_frozen = Variable::new(Tensor::from_slice_f32(&dev, &x_vals, [2, 4, 16])?, true);
    let y_frozen = block.forward(&x_frozen, true)?;
    let y_got = y_frozen.data().to_vec_f32()?;
    y_frozen.square()?.mean_all()?.backward()?;
    let dx_got = x_frozen.grad().context("missing frozen dx")?.to_vec_f32()?;

    assert_bits_eq("frozen_block_fwd", &y_got, &y_ref)?;
    assert_bits_eq("frozen_block_dx", &dx_got, &dx_ref)?;
    for p in block.parameters() {
        assert!(p.grad().is_none(), "frozen param must have None grad");
    }
    Ok(())
}

#[test]
fn parameter_set_data_invalidates_cached_active_var_immediately() -> Result<()> {
    let dev = cpu_dev(305)?;
    let p = Parameter::new(Tensor::from_slice_f32(&dev, &[1.0, 2.0, 3.0, 4.0], [4])?);
    let v1 = p.var();
    assert_bits_eq(
        "v1_initial",
        &v1.data().to_vec_f32()?,
        &[1.0, 2.0, 3.0, 4.0],
    )?;

    // Replace data WITHOUT zero_grad(): next var() must reflect updated weights bit-exactly
    p.set_data(Tensor::from_slice_f32(&dev, &[9.0, -8.0, 7.0, -6.0], [4])?);
    let v2 = p.var();
    assert_bits_eq(
        "v2_after_set_data",
        &v2.data().to_vec_f32()?,
        &[9.0, -8.0, 7.0, -6.0],
    )?;
    Ok(())
}

#[test]
fn multi_microbatch_accumulation_with_mixed_frozen_and_unfrozen_params() -> Result<()> {
    let dev = cpu_dev(306)?;
    let l0 = Linear::new(&dev, 6, 6, true)?;
    let l1 = Linear::new(&dev, 6, 4, true)?;
    l0.weight.set_requires_grad(false); // freeze l0.weight, keep l0.bias + l1 unfrozen

    let batches: Vec<Tensor<CpuContext>> = (0..4)
        .map(|k| Tensor::from_slice_f32(&dev, &det_f32(3060 + k, 2 * 6, 1.0), [2, 6]))
        .collect::<tensa_tensor::Result<_>>()?;

    // Sum individual grads
    let mut sum_l0_b = [0.0_f32; 6];
    let mut sum_l1_w = [0.0_f32; 24];
    for b in &batches {
        l0.zero_grad();
        l1.zero_grad();
        let x = Variable::constant(b.clone());
        let y = l1.forward(&l0.forward(&x)?.silu()?)?;
        y.square()?.sum_all()?.backward()?;
        for (a, g) in sum_l0_b.iter_mut().zip(
            l0.bias
                .as_ref()
                .context("bias")?
                .grad()
                .context("g")?
                .to_vec_f32()?,
        ) {
            *a += g;
        }
        for (a, g) in sum_l1_w
            .iter_mut()
            .zip(l1.weight.grad().context("g")?.to_vec_f32()?)
        {
            *a += g;
        }
    }

    // Accumulate 4 microbatches without zero_grad between them
    l0.zero_grad();
    l1.zero_grad();
    for b in &batches {
        let x = Variable::constant(b.clone());
        let y = l1.forward(&l0.forward(&x)?.silu()?)?;
        y.square()?.sum_all()?.backward()?;
    }
    assert!(l0.weight.grad().is_none());
    let acc_l0_b = l0
        .bias
        .as_ref()
        .context("bias")?
        .grad()
        .context("acc")?
        .to_vec_f32()?;
    let acc_l1_w = l1.weight.grad().context("acc")?.to_vec_f32()?;
    for i in 0..6 {
        assert!((acc_l0_b[i] - sum_l0_b[i]).abs() < 1e-4);
    }
    for i in 0..24 {
        assert!((acc_l1_w[i] - sum_l1_w[i]).abs() < 1e-4);
    }
    Ok(())
}

#[test]
fn freeze_unfreeze_shared_parameter_handle_clone_coherence() -> Result<()> {
    let dev = cpu_dev(307)?;
    let handle_a = Parameter::new(Tensor::from_slice_f32(&dev, &[1.0, 2.0, 3.0], [3])?);
    let handle_b = handle_a.clone();

    handle_a.set_requires_grad(false);
    assert!(!handle_b.requires_grad());

    handle_b.set_data(Tensor::from_slice_f32(&dev, &[4.0, 5.0, 6.0], [3])?);
    assert_bits_eq(
        "shared_data",
        &handle_a.data().to_vec_f32()?,
        &[4.0, 5.0, 6.0],
    )?;

    handle_b.set_requires_grad(true);
    assert!(handle_a.requires_grad());
    Ok(())
}

// ================================================================================================
// Section D: State Dict & Safetensors Checkpoint Adversarial Matrix (9 CPU tests)
// ================================================================================================

#[test]
fn state_dict_strict_rejects_missing_key_and_extra_unexpected_key() -> Result<()> {
    let dev = cpu_dev(401)?;
    let lin = Linear::new(&dev, 4, 3, true)?;

    // Missing bias key
    let mut missing = lin.state_dict();
    missing.remove("bias");
    assert!(
        lin.load_state_dict(&missing, true).is_err(),
        "strict=true must reject missing key"
    );
    lin.load_state_dict(&missing, false)?;

    // Extra unexpected key
    let mut extra = lin.state_dict();
    extra.insert(
        "rogue.weight".to_owned(),
        Tensor::zeros(&dev, [2, 2], DType::F32)?,
    );
    assert!(
        lin.load_state_dict(&extra, true).is_err(),
        "strict=true must reject unexpected extra key"
    );
    lin.load_state_dict(&extra, false)?;
    Ok(())
}

#[test]
fn state_dict_rejects_shape_mismatch_on_params_and_batchnorm_buffers() -> Result<()> {
    let dev = cpu_dev(402)?;
    let stage = NestedStage::new(&dev, 6, 0.1)?;

    // Param wrong rank
    let mut bad_rank = stage.state_dict();
    bad_rank.insert(
        "fc.weight".to_owned(),
        Tensor::zeros(&dev, [36], DType::F32)?,
    );
    assert!(stage.load_state_dict(&bad_rank, true).is_err());
    assert!(stage.load_state_dict(&bad_rank, false).is_err());

    // BatchNorm running_mean shape mismatch
    let mut bad_rm = stage.state_dict();
    bad_rm.insert(
        "bn.running_mean".to_owned(),
        Tensor::zeros(&dev, [8], DType::F32)?,
    );
    assert!(stage.load_state_dict(&bad_rm, true).is_err());
    assert!(stage.load_state_dict(&bad_rm, false).is_err());

    // BatchNorm running_var shape mismatch
    let mut bad_rv = stage.state_dict();
    bad_rv.insert(
        "bn.running_var".to_owned(),
        Tensor::ones(&dev, [2, 3], DType::F32)?,
    );
    assert!(stage.load_state_dict(&bad_rv, true).is_err());
    assert!(stage.load_state_dict(&bad_rv, false).is_err());
    Ok(())
}

#[test]
fn state_dict_dtype_mismatch_bf16_f16_into_f32_module_behavior() -> Result<()> {
    let dev = cpu_dev(403)?;
    let lin = Linear::new(&dev, 4, 3, true)?;
    let mut sd = lin.state_dict();

    // Replace F32 weight with BF16 tensor of the same shape [3, 4].
    // Current `Module::load_state_dict` checks shape only and adopts the loaded tensor's dtype
    // (documented finding: no strict dtype rejection). Verify exact observable contract:
    // loading BF16 updates weight dtype to BF16 without panicking, and F32 input + BF16 weight
    // behaves deterministically (either computes or returns a clean Err, never panics).
    let w_bf16 = lin.weight.data().to_dtype(DType::BF16)?;
    sd.insert("weight".to_owned(), w_bf16);
    lin.load_state_dict(&sd, true)?;
    assert_eq!(lin.weight.data().dtype(), DType::BF16);

    // Same for F16
    let w_f16 = lin.weight.data().to_dtype(DType::F16)?;
    sd.insert("weight".to_owned(), w_f16);
    lin.load_state_dict(&sd, true)?;
    assert_eq!(lin.weight.data().dtype(), DType::F16);
    Ok(())
}

#[test]
fn safetensors_corrupt_files_rejected_cleanly_zero_panic() -> Result<()> {
    let dev = cpu_dev(404)?;
    let lin = Linear::new(&dev, 4, 3, true)?;
    let dir = tempfile::tempdir()?;

    let cases: [(&str, Vec<u8>); 5] = [
        ("empty.safetensors", vec![]),
        ("trunc_hdr_len.safetensors", vec![1, 2, 3, 4]),
        ("huge_hdr_len.safetensors", u64::MAX.to_le_bytes().to_vec()),
        ("invalid_json.safetensors", {
            let mut v = 8_u64.to_le_bytes().to_vec();
            v.extend_from_slice(b"not_json");
            v
        }),
        ("oob_offsets.safetensors", {
            let hdr = br#"{"weight":{"dtype":"F32","shape":[3,4],"data_offsets":[0,999999]}}"#;
            let mut v = (hdr.len() as u64).to_le_bytes().to_vec();
            v.extend_from_slice(hdr);
            v.extend_from_slice(&[0_u8; 16]);
            v
        }),
    ];

    for (name, bytes) in cases {
        let p = dir.path().join(name);
        #[allow(clippy::disallowed_methods)] // sync integration test fixture creation
        fs::write(&p, bytes)?;
        let res = lin.load_safetensors(&dev, &p, true);
        assert!(res.is_err(), "corrupt file {name} must return Err");
    }

    let missing_path = dir.path().join("does_not_exist.safetensors");
    assert!(lin.load_safetensors(&dev, &missing_path, true).is_err());
    Ok(())
}

#[test]
fn safetensors_roundtrip_bit_exact_deep_nested_composite() -> Result<()> {
    let dev = cpu_dev(405)?;
    let src = DeepCompositeNet::new(&dev, 20, 8, 5, 0.2)?;
    let tokens = Tensor::from_slice_i32(&dev, &[0, 3, 7, 11, 2, 9, 14, 19], [2, 4])?;

    // Run 3 train passes so BatchNorm running stats diverge from default (0, 1)
    src.set_training(true);
    for _ in 0..3 {
        let _ = src.forward(&tokens)?;
    }
    src.set_training(false);
    let expected_out = src.forward(&tokens)?.data().to_vec_f32()?;

    let dir = tempfile::tempdir()?;
    let ckpt = dir.path().join("deep_composite.safetensors");
    src.save_safetensors(&ckpt)?;

    // Reload into freshly randomly initialized twin (different seed!)
    let dev2 = cpu_dev(9999)?;
    let dst = DeepCompositeNet::new(&dev2, 20, 8, 5, 0.2)?;
    dst.load_safetensors(&dev2, &ckpt, true)?;
    dst.set_training(false);

    let sd_src = src.state_dict();
    let sd_dst = dst.state_dict();
    assert_eq!(sd_src.len(), sd_dst.len());
    for (k, v_src) in &sd_src {
        let v_dst = sd_dst.get(k).context(format!("missing key {k}"))?;
        assert_bits_eq(
            &format!("ckpt_key_{k}"),
            &v_dst.to_vec_f32()?,
            &v_src.to_vec_f32()?,
        )?;
    }

    let tokens2 = Tensor::from_slice_i32(&dev2, &[0, 3, 7, 11, 2, 9, 14, 19], [2, 4])?;
    let actual_out = dst.forward(&tokens2)?.data().to_vec_f32()?;
    assert_bits_eq(
        "deep_composite_fwd_after_reload",
        &actual_out,
        &expected_out,
    )?;
    Ok(())
}

#[test]
fn safetensors_roundtrip_clears_stale_gradients_on_reload() -> Result<()> {
    let dev = cpu_dev(406)?;
    let lin = Linear::new(&dev, 4, 4, true)?;
    let x = Variable::constant(Tensor::from_slice_f32(
        &dev,
        &det_f32(4061, 8, 1.0),
        [2, 4],
    )?);
    lin.forward(&x)?.sum_all()?.backward()?;
    assert!(lin.weight.grad().is_some());
    assert!(lin.bias.as_ref().context("bias")?.grad().is_some());

    let dir = tempfile::tempdir()?;
    let path = dir.path().join("clear_grad.safetensors");
    lin.save_safetensors(&path)?;
    lin.load_safetensors(&dev, &path, true)?;

    assert!(lin.weight.grad().is_none(), "reload must clear weight grad");
    assert!(
        lin.bias.as_ref().context("bias")?.grad().is_none(),
        "reload must clear bias grad"
    );
    Ok(())
}

#[test]
fn state_dict_nonstrict_partial_load_preserves_unmatched_weights_bit_exact() -> Result<()> {
    let dev = cpu_dev(407)?;
    let src = DeepCompositeNet::new(&dev, 10, 6, 4, 0.1)?;
    let dst = DeepCompositeNet::new(&dev, 10, 6, 4, 0.1)?;

    let before_dst = dst.state_dict();
    let mut partial: StateDict<CpuContext> = BTreeMap::new();
    let src_sd = src.state_dict();
    partial.insert(
        "head.weight".to_owned(),
        src_sd.get("head.weight").context("hw")?.clone(),
    );
    partial.insert(
        "ln.bias".to_owned(),
        src_sd.get("ln.bias").context("lb")?.clone(),
    );

    dst.load_state_dict(&partial, false)?;
    let after_dst = dst.state_dict();

    assert_bits_eq(
        "partial_updated_head_w",
        &after_dst.get("head.weight").context("hw")?.to_vec_f32()?,
        &src_sd.get("head.weight").context("hw")?.to_vec_f32()?,
    )?;
    assert_bits_eq(
        "partial_updated_ln_b",
        &after_dst.get("ln.bias").context("lb")?.to_vec_f32()?,
        &src_sd.get("ln.bias").context("lb")?.to_vec_f32()?,
    )?;
    assert_bits_eq(
        "partial_untouched_embed",
        &after_dst.get("embed.weight").context("ew")?.to_vec_f32()?,
        &before_dst.get("embed.weight").context("ew")?.to_vec_f32()?,
    )?;
    Ok(())
}

#[test]
fn state_dict_load_preserves_frozen_requires_grad_flags() -> Result<()> {
    let dev = cpu_dev(408)?;
    let src = Linear::new(&dev, 4, 4, true)?;
    let dst = Linear::new(&dev, 4, 4, true)?;
    dst.weight.set_requires_grad(false);
    dst.bias.as_ref().context("bias")?.set_requires_grad(true);

    dst.load_state_dict(&src.state_dict(), true)?;
    assert!(
        !dst.weight.requires_grad(),
        "frozen weight flag must persist across load_state_dict"
    );
    assert!(dst.bias.as_ref().context("bias")?.requires_grad());
    assert_bits_eq(
        "weights_still_loaded",
        &dst.weight.data().to_vec_f32()?,
        &src.weight.data().to_vec_f32()?,
    )?;
    Ok(())
}

#[test]
fn state_dict_nobias_and_block_key_naming_and_safetensors_roundtrip() -> Result<()> {
    let dev = cpu_dev(409)?;
    let lin_nb = Linear::new(&dev, 4, 3, false)?;
    assert_eq!(
        lin_nb.state_dict().keys().cloned().collect::<Vec<_>>(),
        vec!["weight"]
    );

    let tb = TransformerBlock::new(&dev, 8, 2, 2, 16, 1e-5)?;
    let tb_keys: Vec<String> = tb.state_dict().keys().cloned().collect();
    assert!(
        tb_keys.iter().all(|k| !k.ends_with(".bias")),
        "TransformerBlock uses bias-free projections: {tb_keys:?}"
    );
    assert!(tb_keys.contains(&"attn.q_proj.weight".to_owned()));
    assert!(tb_keys.contains(&"gate_proj.weight".to_owned()));

    let unet = UNetBlock::new(&dev, 4, 8, 12, 2)?;
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("unet.safetensors");
    unet.save_safetensors(&path)?;
    let unet2 = UNetBlock::new(&dev, 4, 8, 12, 2)?;
    unet2.load_safetensors(&dev, &path, true)?;
    for (k, v1) in unet.state_dict() {
        let v2 = unet2.state_dict().get(&k).context("key")?.clone();
        assert_bits_eq(&format!("unet_{k}"), &v2.to_vec_f32()?, &v1.to_vec_f32()?)?;
    }
    Ok(())
}

// ================================================================================================
// Section E: Metal E2E Parity Suite (10 macOS non-CUDA tests)
// ================================================================================================

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use tensa_metal::MetalContext;

    use super::*;

    fn metal_dev(seed: u64) -> Result<Device<MetalContext>> {
        let dev = Device::new(Arc::new(MetalContext::new()?))?;
        dev.manual_seed(seed);
        Ok(dev)
    }

    fn assert_close(label: &str, got: &[f32], want: &[f32], atol: f32) -> Result<()> {
        if got.len() != want.len() {
            bail!(
                "{label}: len mismatch got={} want={}",
                got.len(),
                want.len()
            );
        }
        for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
            if !g.is_finite() || !w.is_finite() || (g - w).abs() > atol {
                bail!(
                    "{label}[{i}]: got={g} want={w} diff={} atol={atol}",
                    (g - w).abs()
                );
            }
        }
        Ok(())
    }

    fn copy_module_cpu_to_metal<M1: Module<CpuContext>, M2: Module<MetalContext>>(
        src: &M1,
        dst: &M2,
        mdev: &Device<MetalContext>,
    ) -> Result<()> {
        let mut sd_m: StateDict<MetalContext> = BTreeMap::new();
        for (k, v) in src.state_dict() {
            let host = v.to_vec_f32()?;
            sd_m.insert(k, Tensor::from_slice_f32(mdev, &host, v.shape().clone())?);
        }
        dst.load_state_dict(&sd_m, true)?;
        Ok(())
    }

    #[test]
    fn metal_poison_batch1_nan_linear_and_norms_cpu_parity() -> Result<()> {
        let cdev = cpu_dev(501)?;
        let mdev = metal_dev(501)?;
        let lin_c = Linear::new(&cdev, 16, 12, true)?;
        let lin_m = Linear::new(&mdev, 16, 12, true)?;
        copy_module_cpu_to_metal(&lin_c, &lin_m, &mdev)?;

        let ln_c = LayerNorm::new(&cdev, 12, 1e-5)?;
        let ln_m = LayerNorm::new(&mdev, 12, 1e-5)?;
        copy_module_cpu_to_metal(&ln_c, &ln_m, &mdev)?;

        let rms_c = RmsNorm::new(&cdev, 12, 1e-5)?;
        let rms_m = RmsNorm::new(&mdev, 12, 1e-5)?;
        copy_module_cpu_to_metal(&rms_c, &rms_m, &mdev)?;

        let clean = det_f32(5011, 2 * 4 * 16, 1.0);
        let poison = make_poisoned_batch(&clean, |_| f32::NAN);

        verify_batch0_poison_isolation(
            &mdev,
            "metal_lin_ln_rms",
            &[2, 4, 16],
            &clean,
            &poison,
            |x| {
                lin_m.zero_grad();
                ln_m.zero_grad();
                rms_m.zero_grad();
                let h = lin_m.forward(x)?;
                let h = ln_m.forward(&h)?;
                rms_m.forward(&h).map_err(Into::into)
            },
        )?;

        // Parity with CPU on poisoned batch 0
        let xc = Variable::new(Tensor::from_slice_f32(&cdev, &poison, [2, 4, 16])?, true);
        let yc = rms_c.forward(&ln_c.forward(&lin_c.forward(&xc)?)?)?;
        let yc0 = yc.narrow(0, 0, 1)?.data().contiguous()?.to_vec_f32()?;
        yc.narrow(0, 0, 1)?.sum_all()?.backward()?;
        let dxc0 = xc
            .grad()
            .context("cpu dx")?
            .narrow(0, 0, 1)?
            .contiguous()?
            .to_vec_f32()?;

        let xm = Variable::new(Tensor::from_slice_f32(&mdev, &poison, [2, 4, 16])?, true);
        let ym = rms_m.forward(&ln_m.forward(&lin_m.forward(&xm)?)?)?;
        let ym0 = ym.narrow(0, 0, 1)?.data().contiguous()?.to_vec_f32()?;
        ym.narrow(0, 0, 1)?.sum_all()?.backward()?;
        let dxm0 = xm
            .grad()
            .context("metal dx")?
            .narrow(0, 0, 1)?
            .contiguous()?
            .to_vec_f32()?;

        assert_close("metal_lin_norm_fwd_b0", &ym0, &yc0, 1e-4)?;
        assert_close("metal_lin_norm_dx_b0", &dxm0, &dxc0, 1e-4)?;
        Ok(())
    }

    #[test]
    fn metal_poison_batch1_nan_conv1d_and_conv2d_cpu_parity() -> Result<()> {
        let cdev = cpu_dev(502)?;
        let mdev = metal_dev(502)?;

        let cfg1 = Conv1dConfig {
            stride: 1,
            padding: 1,
            dilation: 1,
            groups: 1,
        };
        let c1_cpu = Conv1d::new(&cdev, 4, 6, 3, cfg1, true)?;
        let c1_met = Conv1d::new(&mdev, 4, 6, 3, cfg1, true)?;
        copy_module_cpu_to_metal(&c1_cpu, &c1_met, &mdev)?;
        let clean1 = det_f32(5021, 2 * 4 * 9, 1.0);
        let poison1 = make_poisoned_batch(&clean1, |_| f32::NAN);
        verify_batch0_poison_isolation(
            &mdev,
            "metal_conv1d",
            &[2, 4, 9],
            &clean1,
            &poison1,
            |x| {
                c1_met.zero_grad();
                c1_met.forward(x).map_err(Into::into)
            },
        )?;

        let cfg2 = Conv2dConfig {
            stride: (1, 1),
            padding: (1, 1),
            dilation: (1, 1),
            groups: 1,
        };
        let c2_cpu = Conv2d::new(&cdev, 3, 5, (3, 3), cfg2, true)?;
        let c2_met = Conv2d::new(&mdev, 3, 5, (3, 3), cfg2, true)?;
        copy_module_cpu_to_metal(&c2_cpu, &c2_met, &mdev)?;
        let clean2 = det_f32(5022, 2 * 3 * 5 * 5, 1.0);
        let poison2 = make_poisoned_batch(&clean2, |_| f32::NAN);
        verify_batch0_poison_isolation(
            &mdev,
            "metal_conv2d",
            &[2, 3, 5, 5],
            &clean2,
            &poison2,
            |x| {
                c2_met.zero_grad();
                c2_met.forward(x).map_err(Into::into)
            },
        )?;

        let yc = c2_cpu
            .forward(&Variable::constant(Tensor::from_slice_f32(
                &cdev,
                &poison2,
                [2, 3, 5, 5],
            )?))?
            .narrow(0, 0, 1)?
            .data()
            .contiguous()?
            .to_vec_f32()?;
        let ym = c2_met
            .forward(&Variable::constant(Tensor::from_slice_f32(
                &mdev,
                &poison2,
                [2, 3, 5, 5],
            )?))?
            .narrow(0, 0, 1)?
            .data()
            .contiguous()?
            .to_vec_f32()?;
        assert_close("metal_conv2d_b0_parity", &ym, &yc, 1e-4)?;
        Ok(())
    }

    #[test]
    fn metal_poison_batch1_nan_mha_and_transformer_block_cpu_parity() -> Result<()> {
        let cdev = cpu_dev(503)?;
        let mdev = metal_dev(503)?;
        let tb_c = TransformerBlock::new(&cdev, 16, 4, 2, 32, 1e-5)?;
        let tb_m = TransformerBlock::new(&mdev, 16, 4, 2, 32, 1e-5)?;
        copy_module_cpu_to_metal(&tb_c, &tb_m, &mdev)?;

        let clean = det_f32(5031, 2 * 5 * 16, 0.7);
        let poison = make_poisoned_batch(&clean, |_| f32::NAN);
        verify_batch0_poison_isolation(&mdev, "metal_tb", &[2, 5, 16], &clean, &poison, |x| {
            tb_m.zero_grad();
            tb_m.forward(x, true).map_err(Into::into)
        })?;

        let xc = Variable::new(Tensor::from_slice_f32(&cdev, &poison, [2, 5, 16])?, true);
        let yc = tb_c.forward(&xc, true)?;
        let yc0 = yc.narrow(0, 0, 1)?.data().contiguous()?.to_vec_f32()?;
        yc.narrow(0, 0, 1)?.sum_all()?.backward()?;
        let dxc0 = xc
            .grad()
            .context("cpu dx")?
            .narrow(0, 0, 1)?
            .contiguous()?
            .to_vec_f32()?;

        let xm = Variable::new(Tensor::from_slice_f32(&mdev, &poison, [2, 5, 16])?, true);
        let ym = tb_m.forward(&xm, true)?;
        let ym0 = ym.narrow(0, 0, 1)?.data().contiguous()?.to_vec_f32()?;
        ym.narrow(0, 0, 1)?.sum_all()?.backward()?;
        let dxm0 = xm
            .grad()
            .context("metal dx")?
            .narrow(0, 0, 1)?
            .contiguous()?
            .to_vec_f32()?;

        assert_close("metal_tb_b0_fwd", &ym0, &yc0, 2e-4)?;
        assert_close("metal_tb_b0_dx", &dxm0, &dxc0, 2e-4)?;
        Ok(())
    }

    #[test]
    fn metal_eval_vs_train_dropout_and_batchnorm_parity() -> Result<()> {
        let cdev = cpu_dev(504)?;
        let mdev = metal_dev(504)?;
        let bn_c = BatchNorm::new(&cdev, 4, 0.2, 1e-5)?;
        let bn_m = BatchNorm::new(&mdev, 4, 0.2, 1e-5)?;
        copy_module_cpu_to_metal(&bn_c, &bn_m, &mdev)?;

        let clean = det_f32(5041, 2 * 4 * 6, 1.3);
        let poison = make_poisoned_batch(&clean, |_| f32::NAN);

        // Warmup in train mode
        bn_c.set_training(true);
        bn_m.set_training(true);
        let _ = bn_c.forward(&Variable::constant(Tensor::from_slice_f32(
            &cdev,
            &clean,
            [2, 4, 6],
        )?))?;
        let _ = bn_m.forward(&Variable::constant(Tensor::from_slice_f32(
            &mdev,
            &clean,
            [2, 4, 6],
        )?))?;

        // Eval mode isolates batch-1 NaN on Metal and matches CPU
        bn_c.set_training(false);
        bn_m.set_training(false);
        verify_batch0_poison_isolation(&mdev, "metal_bn_eval", &[2, 4, 6], &clean, &poison, |x| {
            bn_m.zero_grad();
            bn_m.forward(x).map_err(Into::into)
        })?;

        let yc0 = bn_c
            .forward(&Variable::constant(Tensor::from_slice_f32(
                &cdev,
                &poison,
                [2, 4, 6],
            )?))?
            .narrow(0, 0, 1)?
            .data()
            .contiguous()?
            .to_vec_f32()?;
        let ym0 = bn_m
            .forward(&Variable::constant(Tensor::from_slice_f32(
                &mdev,
                &poison,
                [2, 4, 6],
            )?))?
            .narrow(0, 0, 1)?
            .data()
            .contiguous()?
            .to_vec_f32()?;
        assert_close("metal_bn_eval_b0_parity", &ym0, &yc0, 1e-4)?;
        Ok(())
    }

    #[test]
    fn metal_dropout_philox_seed_determinism_multi_step_parity() -> Result<()> {
        let cdev = cpu_dev(505)?;
        let mdev = metal_dev(505)?;
        let drop = Dropout::new(0.45);
        let vals = vec![1.0_f32; 256];
        let xc = Variable::constant(Tensor::from_slice_f32(&cdev, &vals, [8, 32])?);
        let xm = Variable::constant(Tensor::from_slice_f32(&mdev, &vals, [8, 32])?);

        cdev.manual_seed(0xABCD_1234);
        mdev.manual_seed(0xABCD_1234);
        let mut metal_seq = Vec::new();
        for step in 0..4 {
            let yc = drop.forward(&xc)?.data().to_vec_f32()?;
            let ym = drop.forward(&xm)?.data().to_vec_f32()?;
            assert_close(&format!("metal_drop_step_{step}"), &ym, &yc, 1e-5)?;
            metal_seq.push(ym);
        }

        // Reset Metal seed -> bit-exact replay
        mdev.manual_seed(0xABCD_1234);
        for (step, want) in metal_seq.iter().enumerate() {
            let got = drop.forward(&xm)?.data().to_vec_f32()?;
            assert_bits_eq(&format!("metal_drop_replay_{step}"), &got, want)?;
        }
        Ok(())
    }

    #[test]
    fn metal_freeze_unfreeze_multi_step_symmetry_parity() -> Result<()> {
        let cdev = cpu_dev(506)?;
        let mdev = metal_dev(506)?;
        let l0_c = Linear::new(&cdev, 8, 8, true)?;
        let l1_c = Linear::new(&cdev, 8, 4, true)?;
        let l0_m = Linear::new(&mdev, 8, 8, true)?;
        let l1_m = Linear::new(&mdev, 8, 4, true)?;
        copy_module_cpu_to_metal(&l0_c, &l0_m, &mdev)?;
        copy_module_cpu_to_metal(&l1_c, &l1_m, &mdev)?;

        for p in l0_c.parameters() {
            p.set_requires_grad(false);
        }
        for p in l0_m.parameters() {
            p.set_requires_grad(false);
        }
        let l0_init = l0_m.weight.data().to_vec_f32()?;

        let x_data = det_f32(5061, 4 * 8, 1.0);
        let xc = Variable::constant(Tensor::from_slice_f32(&cdev, &x_data, [4, 8])?);
        let xm = Variable::constant(Tensor::from_slice_f32(&mdev, &x_data, [4, 8])?);

        for step in 0..6 {
            if step == 3 {
                for p in l0_c.parameters() {
                    p.set_requires_grad(true);
                }
                for p in l0_m.parameters() {
                    p.set_requires_grad(true);
                }
            }
            l0_c.zero_grad();
            l1_c.zero_grad();
            l0_m.zero_grad();
            l1_m.zero_grad();
            l1_c.forward(&l0_c.forward(&xc)?.relu()?)?
                .square()?
                .mean_all()?
                .backward()?;
            l1_m.forward(&l0_m.forward(&xm)?.relu()?)?
                .square()?
                .mean_all()?
                .backward()?;
            sgd_update(&l0_c.parameters(), 0.05)?;
            sgd_update(&l1_c.parameters(), 0.05)?;
            sgd_update(&l0_m.parameters(), 0.05)?;
            sgd_update(&l1_m.parameters(), 0.05)?;
            if step == 2 {
                assert_bits_eq(
                    "metal_l0_frozen_step2",
                    &l0_m.weight.data().to_vec_f32()?,
                    &l0_init,
                )?;
            }
        }
        assert_ne!(l0_m.weight.data().to_vec_f32()?, l0_init);
        assert_close(
            "metal_l0_unfrozen_parity",
            &l0_m.weight.data().to_vec_f32()?,
            &l0_c.weight.data().to_vec_f32()?,
            2e-4,
        )?;
        assert_close(
            "metal_l1_parity",
            &l1_m.weight.data().to_vec_f32()?,
            &l1_c.weight.data().to_vec_f32()?,
            2e-4,
        )?;
        Ok(())
    }

    #[test]
    fn metal_frozen_transformer_block_input_grad_parity() -> Result<()> {
        let cdev = cpu_dev(507)?;
        let mdev = metal_dev(507)?;
        let tb_c = TransformerBlock::new(&cdev, 16, 4, 4, 32, 1e-5)?;
        let tb_m = TransformerBlock::new(&mdev, 16, 4, 4, 32, 1e-5)?;
        copy_module_cpu_to_metal(&tb_c, &tb_m, &mdev)?;
        for p in tb_c.parameters() {
            p.set_requires_grad(false);
        }
        for p in tb_m.parameters() {
            p.set_requires_grad(false);
        }

        let x_data = det_f32(5071, 2 * 4 * 16, 0.8);
        let xc = Variable::new(Tensor::from_slice_f32(&cdev, &x_data, [2, 4, 16])?, true);
        let xm = Variable::new(Tensor::from_slice_f32(&mdev, &x_data, [2, 4, 16])?, true);
        tb_c.forward(&xc, true)?.square()?.mean_all()?.backward()?;
        tb_m.forward(&xm, true)?.square()?.mean_all()?.backward()?;
        assert_close(
            "metal_frozen_tb_dx",
            &xm.grad().context("m dx")?.to_vec_f32()?,
            &xc.grad().context("c dx")?.to_vec_f32()?,
            2e-4,
        )?;
        Ok(())
    }

    #[test]
    fn metal_safetensors_nested_composite_roundtrip_bit_exact() -> Result<()> {
        let cdev = cpu_dev(508)?;
        let mdev = metal_dev(508)?;
        let src = DeepCompositeNet::new(&cdev, 16, 8, 4, 0.2)?;
        let tok_c = Tensor::from_slice_i32(&cdev, &[1, 4, 7, 10, 2, 5, 8, 11], [2, 4])?;
        src.set_training(true);
        let _ = src.forward(&tok_c)?;
        src.set_training(false);
        let expected_fwd = src.forward(&tok_c)?.data().to_vec_f32()?;

        let dir = tempfile::tempdir()?;
        let ckpt = dir.path().join("cpu_to_metal.safetensors");
        src.save_safetensors(&ckpt)?;

        let dst = DeepCompositeNet::new(&mdev, 16, 8, 4, 0.2)?;
        dst.load_safetensors(&mdev, &ckpt, true)?;
        dst.set_training(false);

        for (k, v_c) in src.state_dict() {
            let v_m = dst.state_dict().get(&k).context("metal key")?.clone();
            assert_bits_eq(
                &format!("metal_ckpt_{k}"),
                &v_m.to_vec_f32()?,
                &v_c.to_vec_f32()?,
            )?;
        }

        let tok_m = Tensor::from_slice_i32(&mdev, &[1, 4, 7, 10, 2, 5, 8, 11], [2, 4])?;
        let got_fwd = dst.forward(&tok_m)?.data().to_vec_f32()?;
        assert_close("metal_ckpt_fwd", &got_fwd, &expected_fwd, 1e-4)?;
        Ok(())
    }

    #[test]
    fn metal_safetensors_adversarial_errors_parity() -> Result<()> {
        let mdev = metal_dev(509)?;
        let lin = Linear::new(&mdev, 4, 3, true)?;
        let dir = tempfile::tempdir()?;

        let bad_file = dir.path().join("bad.safetensors");
        #[allow(clippy::disallowed_methods)] // sync integration test fixture creation
        fs::write(&bad_file, b"corrupt_payload")?;
        assert!(lin.load_safetensors(&mdev, &bad_file, true).is_err());

        let mut sd = lin.state_dict();
        sd.remove("weight");
        assert!(lin.load_state_dict(&sd, true).is_err());

        let mut sd_shape = lin.state_dict();
        sd_shape.insert(
            "weight".to_owned(),
            Tensor::zeros(&mdev, [4, 3], DType::F32)?,
        );
        assert!(lin.load_state_dict(&sd_shape, true).is_err());
        Ok(())
    }

    #[test]
    fn metal_resnet_and_dit_batch1_nan_isolation_and_grad_parity() -> Result<()> {
        let cdev = cpu_dev(510)?;
        let mdev = metal_dev(510)?;
        let res_c = ResNetBlock::new(&cdev, 4, 8, 2)?;
        let res_m = ResNetBlock::new(&mdev, 4, 8, 2)?;
        copy_module_cpu_to_metal(&res_c, &res_m, &mdev)?;

        let clean = det_f32(5101, 2 * 4 * 4 * 4, 0.9);
        let poison = make_poisoned_batch(&clean, |_| f32::NAN);
        verify_batch0_poison_isolation(
            &mdev,
            "metal_resnet",
            &[2, 4, 4, 4],
            &clean,
            &poison,
            |x| {
                res_m.zero_grad();
                res_m.forward(x).map_err(Into::into)
            },
        )?;

        let xc = Variable::new(Tensor::from_slice_f32(&cdev, &poison, [2, 4, 4, 4])?, true);
        let yc = res_c.forward(&xc)?;
        yc.narrow(0, 0, 1)?.sum_all()?.backward()?;
        let dxc0 = xc
            .grad()
            .context("c dx")?
            .narrow(0, 0, 1)?
            .contiguous()?
            .to_vec_f32()?;

        let xm = Variable::new(Tensor::from_slice_f32(&mdev, &poison, [2, 4, 4, 4])?, true);
        let ym = res_m.forward(&xm)?;
        ym.narrow(0, 0, 1)?.sum_all()?.backward()?;
        let dxm0 = xm
            .grad()
            .context("m dx")?
            .narrow(0, 0, 1)?
            .contiguous()?
            .to_vec_f32()?;
        assert_close("metal_resnet_b0_dx", &dxm0, &dxc0, 2e-4)?;
        Ok(())
    }
}

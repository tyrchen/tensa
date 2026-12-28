//! Linear and Embedding layers (`clade:DES-504`).
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
};

use tensa_autograd::{Variable, dora_linear};
use tensa_tensor::{Device, PrimBackend, Tensor};

use crate::{
    error::Result,
    init,
    module::{Module, Parameter, join_prefix},
};

/// Affine linear transformation `y = x @ W^T + b` (`W: [out_features, in_features]`).
#[derive(Debug)]
pub struct Linear<B: PrimBackend> {
    /// Weight matrix `[out_features, in_features]`.
    pub weight: Parameter<B>,
    /// Optional bias vector `[out_features]`.
    pub bias: Option<Parameter<B>>,
}

impl<B: PrimBackend> Clone for Linear<B> {
    fn clone(&self) -> Self {
        Self {
            weight: self.weight.clone(),
            bias: self.bias.clone(),
        }
    }
}

impl<B: PrimBackend> Linear<B> {
    /// Creates a Kaiming-initialized [`Linear`] layer.
    ///
    /// # Errors
    /// Propagates allocation/RNG errors.
    pub fn new(
        dev: &Device<B>,
        in_features: usize,
        out_features: usize,
        use_bias: bool,
    ) -> Result<Self> {
        let w = init::kaiming_uniform(dev, [out_features, in_features], 5.0_f32.sqrt())?;
        let bias = if use_bias {
            let bound = 1.0 / (in_features.max(1) as f32).sqrt();
            Some(Parameter::new(Tensor::rand_range(
                dev,
                [out_features],
                -bound,
                bound,
            )?))
        } else {
            None
        };
        Ok(Self {
            weight: Parameter::new(w),
            bias,
        })
    }

    /// Forward pass `x @ W^T + b`.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn forward(&self, x: &Variable<B>) -> Result<Variable<B>> {
        let b_var = self.bias.as_ref().map(Parameter::var);
        Ok(x.linear(&self.weight.var(), b_var.as_ref())?)
    }
}

impl<B: PrimBackend> Module<B> for Linear<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        out.insert(join_prefix(prefix, "weight"), self.weight.clone());
        if let Some(ref b) = self.bias {
            out.insert(join_prefix(prefix, "bias"), b.clone());
        }
    }
}

/// Token lookup embedding table `[num_embeddings, embedding_dim]`.
#[derive(Debug, Clone)]
pub struct Embedding<B: PrimBackend> {
    /// Embedding matrix `[vocab, dim]`.
    pub weight: Parameter<B>,
}

impl<B: PrimBackend> Embedding<B> {
    /// Creates an `N(0, 0.02^2)`-initialized [`Embedding`] table.
    ///
    /// # Errors
    /// Propagates allocation/RNG errors.
    pub fn new(dev: &Device<B>, num_embeddings: usize, embedding_dim: usize) -> Result<Self> {
        let w = Tensor::randn_scaled(dev, [num_embeddings, embedding_dim], 0.0, 0.02)?;
        Ok(Self {
            weight: Parameter::new(w),
        })
    }

    /// Looks up rows for an N-D `I32` index tensor `indices` (`[...] -> [..., embedding_dim]`).
    ///
    /// # Errors
    /// Propagates shape/dtype/execution errors.
    pub fn forward(&self, indices: &Tensor<B>) -> Result<Variable<B>> {
        let flat_idx = indices.reshape([indices.numel()])?;
        let looked = self.weight.var().index_select(0, &flat_idx)?;
        let mut out_dims = indices.dims().to_vec();
        out_dims.push(self.weight.shape().dims()[1]);
        Ok(looked.reshape(out_dims)?)
    }
}

impl<B: PrimBackend> Module<B> for Embedding<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        out.insert(join_prefix(prefix, "weight"), self.weight.clone());
    }
}

/// Low-Rank Adaptation (`LoRA`) configuration for [`LoraLinear`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoraConfig {
    /// Low-rank bottleneck dimension (`0` disables the LoRA branch).
    pub rank: usize,
    /// Scaling numerator (`scale = alpha / rank`).
    pub alpha: f32,
}

impl Default for LoraConfig {
    fn default() -> Self {
        Self {
            rank: 0,
            alpha: 16.0,
        }
    }
}

/// Linear layer with an optional trainable low-rank `LoRA` branch
/// (`y = x @ W^T + b + (alpha / r) * (x @ A^T) @ B^T`), supporting zero-overhead inference weight
/// folding via [`LoraLinear::merge_into_base`] and reversible [`LoraLinear::unmerge_from_base`].
#[derive(Debug)]
pub struct LoraLinear<B: PrimBackend> {
    /// Base linear projection (`W: [out_features, in_features]`).
    pub base: Linear<B>,
    /// Optional LoRA down-projection `A: [rank, in_features]`.
    pub lora_a: Option<Parameter<B>>,
    /// Optional LoRA up-projection `B: [out_features, rank]` (zero-initialized).
    pub lora_b: Option<Parameter<B>>,
    /// Effective LoRA scaling factor (`alpha / rank`).
    pub scale: f32,
    merged: Arc<AtomicBool>,
}

impl<B: PrimBackend> Clone for LoraLinear<B> {
    fn clone(&self) -> Self {
        Self {
            base: self.base.clone(),
            lora_a: self.lora_a.clone(),
            lora_b: self.lora_b.clone(),
            scale: self.scale,
            merged: Arc::clone(&self.merged),
        }
    }
}

impl<B: PrimBackend> LoraLinear<B> {
    /// Creates a [`LoraLinear`] with Kaiming-initialized base weights and zero-initialized LoRA
    /// delta (`B = 0` so the adapter starts as an exact identity perturbation).
    ///
    /// # Errors
    /// Propagates allocation/RNG errors.
    pub fn new(
        dev: &Device<B>,
        in_features: usize,
        out_features: usize,
        use_bias: bool,
        lora: LoraConfig,
    ) -> Result<Self> {
        let base = Linear::new(dev, in_features, out_features, use_bias)?;
        let (lora_a, lora_b, scale) = if lora.rank > 0 {
            let bound = (1.0 / in_features.max(1) as f32).sqrt();
            let a = Parameter::new(Tensor::rand_range(
                dev,
                [lora.rank, in_features],
                -bound,
                bound,
            )?);
            let b = Parameter::new(init::zeros(dev, [out_features, lora.rank])?);
            (Some(a), Some(b), lora.alpha / lora.rank as f32)
        } else {
            (None, None, 0.0)
        };
        Ok(Self {
            base,
            lora_a,
            lora_b,
            scale,
            merged: Arc::new(AtomicBool::new(false)),
        })
    }

    /// Returns `true` when the LoRA delta has been folded into [`Self::base`] for zero-overhead
    /// inference.
    #[must_use]
    pub fn is_merged(&self) -> bool {
        self.merged.load(Ordering::Acquire)
    }

    /// Returns `true` when this layer has an active LoRA branch (`rank > 0`).
    #[must_use]
    pub const fn has_lora(&self) -> bool {
        self.lora_a.is_some() && self.lora_b.is_some()
    }

    /// Freezes the base weight/bias parameters and enables gradients exclusively on `lora_a` and
    /// `lora_b`.
    pub fn freeze_base(&self) {
        self.base.weight.set_requires_grad(false);
        if let Some(ref b) = self.base.bias {
            b.set_requires_grad(false);
        }
        if let (Some(a), Some(b)) = (&self.lora_a, &self.lora_b) {
            a.set_requires_grad(true);
            b.set_requires_grad(true);
        }
    }

    /// Folds `scale * (B @ A)` directly into `base.weight` for zero-overhead inference. Calling
    /// this when already merged or when `rank == 0` is a no-op.
    ///
    /// # Errors
    /// Propagates GPU matmul/add errors.
    pub fn merge_into_base(&mut self) -> Result<()> {
        if self.is_merged() {
            return Ok(());
        }
        if let (Some(a), Some(b)) = (&self.lora_a, &self.lora_b) {
            let delta = b.data().matmul(&a.data())?.mul_scalar(self.scale)?;
            let merged_w = self.base.weight.data().add(&delta)?;
            self.base.weight.set_data(merged_w);
            self.merged.store(true, Ordering::Release);
        }
        Ok(())
    }

    /// Reverses [`Self::merge_into_base`], subtracting `scale * (B @ A)` from `base.weight` so
    /// training or adapter hot-swapping can resume cleanly.
    ///
    /// # Errors
    /// Propagates GPU matmul/sub errors.
    pub fn unmerge_from_base(&mut self) -> Result<()> {
        if !self.is_merged() {
            return Ok(());
        }
        if let (Some(a), Some(b)) = (&self.lora_a, &self.lora_b) {
            let delta = b.data().matmul(&a.data())?.mul_scalar(self.scale)?;
            let orig_w = self.base.weight.data().sub(&delta)?;
            self.base.weight.set_data(orig_w);
            self.merged.store(false, Ordering::Release);
        }
        Ok(())
    }

    /// Forward pass `[..., in_features] -> [..., out_features]`. When merged (or `rank == 0`),
    /// dispatches a single fused base linear projection with zero extra LoRA overhead.
    ///
    /// # Errors
    /// Propagates linear arithmetic errors.
    pub fn forward(&self, x: &Variable<B>) -> Result<Variable<B>> {
        let y = self.base.forward(x)?;
        if self.is_merged() {
            return Ok(y);
        }
        if let (Some(a), Some(b)) = (&self.lora_a, &self.lora_b) {
            let h = x.linear(&a.var(), None)?;
            let delta = h.linear(&b.var(), None)?.mul_scalar(self.scale)?;
            Ok(y.add(&delta)?)
        } else {
            Ok(y)
        }
    }

    /// Collects only the LoRA adapter parameters (`lora_a`, `lora_b`) keyed under `prefix`.
    pub fn lora_named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        if let (Some(a), Some(b)) = (&self.lora_a, &self.lora_b) {
            out.insert(join_prefix(prefix, "lora_a"), a.clone());
            out.insert(join_prefix(prefix, "lora_b"), b.clone());
        }
    }
}

impl<B: PrimBackend> Module<B> for LoraLinear<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.base.named_parameters(prefix, out);
        self.lora_named_parameters(prefix, out);
    }
}

/// Trainable Weight-Decomposed Low-Rank Adaptation (`DoRA`, Liu et al. 2024) linear layer
/// (`clade:DES-545` §4.3, `clade:PLAN-125` PR-1.2).
///
/// Computes `W_eff = magnitude * (W_base + scaling * (B @ A)) / ||W_base + scaling * (B @ A)||_row`
/// and supports exact reversible weight folding via [`DoraLinearLayer::merge_into_base`] /
/// [`DoraLinearLayer::unmerge_from_base`] for zero-overhead inference.
#[derive(Debug)]
struct DoraMergeState<B: PrimBackend> {
    merged: bool,
    unmerged_base: Option<Tensor<B>>,
}

/// Weight-Decomposed Low-Rank Adaptation (`DoRA`, Liu et al. 2024) linear layer supporting
/// frozen base weights, reversible `merge_into_base`/`unmerge_from_base`, and safe `state_dict`
/// serialization (`clade:DES-545` §4.3, `clade:PLAN-125` PR-1.2).
#[derive(Debug)]
pub struct DoraLinearLayer<B: PrimBackend> {
    /// Base weight `[out_features, in_features]` (frozen by default via
    /// [`Self::from_base_weight`]).
    pub w_base: Parameter<B>,
    /// Optional additive bias `[out_features]`.
    pub bias: Option<Parameter<B>>,
    /// Trainable LoRA A matrix `[rank, in_features]`.
    pub lora_a: Parameter<B>,
    /// Trainable LoRA B matrix `[out_features, rank]`.
    pub lora_b: Parameter<B>,
    /// Trainable per-row magnitude vector `[out_features, 1]`.
    pub magnitude: Parameter<B>,
    /// Scaling factor `alpha / rank`.
    pub scaling: f32,
    /// Numerical stability epsilon for row-norm normalization.
    pub eps: f32,
    merge_state: Arc<Mutex<DoraMergeState<B>>>,
}

impl<B: PrimBackend> Clone for DoraLinearLayer<B> {
    fn clone(&self) -> Self {
        Self {
            w_base: self.w_base.clone(),
            bias: self.bias.clone(),
            lora_a: self.lora_a.clone(),
            lora_b: self.lora_b.clone(),
            magnitude: self.magnitude.clone(),
            scaling: self.scaling,
            eps: self.eps,
            merge_state: Arc::clone(&self.merge_state),
        }
    }
}

impl<B: PrimBackend> DoraLinearLayer<B> {
    /// Wraps a base weight tensor with DoRA rank-`r` adapters (initializes `magnitude =
    /// ||W_base||_row` and `lora_b = 0` so step 0 reproduces `W_base` identically).
    ///
    /// # Errors
    /// Propagates allocation, shape, or RNG errors.
    pub fn from_base_weight(base_weight: Tensor<B>, rank: usize, alpha: f32) -> Result<Self> {
        Self::from_base_weight_and_bias(base_weight, None, rank, alpha)
    }

    /// Wraps a base weight tensor and optional bias with DoRA rank-`r` adapters.
    ///
    /// # Errors
    /// Propagates allocation, shape, or RNG errors.
    pub fn from_base_weight_and_bias(
        base_weight: Tensor<B>,
        bias: Option<Tensor<B>>,
        rank: usize,
        alpha: f32,
    ) -> Result<Self> {
        if base_weight.rank() != 2 {
            return Err(crate::error::NnError::InvalidModule(format!(
                "DoraLinearLayer requires 2D base_weight, got {:?}",
                base_weight.dims()
            )));
        }
        if rank == 0 {
            return Err(crate::error::NnError::InvalidModule(
                "DoraLinearLayer requires rank >= 1".to_owned(),
            ));
        }
        if !alpha.is_finite() {
            return Err(crate::error::NnError::InvalidModule(format!(
                "DoraLinearLayer requires finite alpha, got {alpha}"
            )));
        }
        let (out_f, in_f) = (base_weight.dims()[0], base_weight.dims()[1]);
        let dtype = base_weight.dtype();
        if let Some(ref b) = bias
            && (b.rank() != 1 || b.dims()[0] != out_f)
        {
            return Err(crate::error::NnError::InvalidModule(format!(
                "DoraLinearLayer bias must have shape [{out_f}], got {:?}",
                b.dims()
            )));
        }
        let eps = 1e-8_f32;
        let dev = base_weight.device();
        let row_norm = base_weight
            .square()?
            .sum_dim(1, true)?
            .add_scalar(eps)?
            .sqrt()?;
        let lora_a_f32 = init::kaiming_uniform(dev, [rank, in_f], 5.0_f32.sqrt())?;
        let lora_b_f32 = init::zeros(dev, [out_f, rank])?;
        let lora_a = if dtype == tensa_core::DType::F32 {
            lora_a_f32
        } else {
            lora_a_f32.to_dtype(dtype)?
        };
        let lora_b = if dtype == tensa_core::DType::F32 {
            lora_b_f32
        } else {
            lora_b_f32.to_dtype(dtype)?
        };
        Ok(Self {
            w_base: Parameter::with_requires_grad(base_weight, false),
            bias: bias.map(|b| Parameter::with_requires_grad(b, false)),
            lora_a: Parameter::new(lora_a),
            lora_b: Parameter::new(lora_b),
            magnitude: Parameter::new(row_norm),
            scaling: alpha / (rank as f32),
            eps,
            merge_state: Arc::new(Mutex::new(DoraMergeState {
                merged: false,
                unmerged_base: None,
            })),
        })
    }

    /// Freezes the base weight/bias and enables gradients exclusively on `lora_a`, `lora_b`, and
    /// `magnitude`.
    pub fn freeze_base(&self) {
        self.w_base.set_requires_grad(false);
        if let Some(ref b) = self.bias {
            b.set_requires_grad(false);
        }
        self.lora_a.set_requires_grad(true);
        self.lora_b.set_requires_grad(true);
        self.magnitude.set_requires_grad(true);
    }

    /// Returns `true` when the effective DoRA weight has been folded into [`Self::w_base`].
    #[must_use]
    pub fn is_merged(&self) -> bool {
        self.merge_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .merged
    }

    /// Computes and folds `W_eff = magnitude * (W_base + scaling * (B @ A)) / row_norm` into
    /// `w_base` for zero-overhead inference. Thread-safe and idempotent across clones.
    ///
    /// # Errors
    /// Propagates GPU arithmetic or mutex errors.
    pub fn merge_into_base(&mut self) -> Result<()> {
        let mut st = self.merge_state.lock().map_err(|_| {
            crate::error::NnError::InvalidModule("DoraLinearLayer merge_state poisoned".to_owned())
        })?;
        if st.merged {
            return Ok(());
        }
        let orig = self.w_base.data().deep_copy()?;
        let delta = self
            .lora_b
            .data()
            .matmul(&self.lora_a.data())?
            .mul_scalar(self.scaling)?;
        let combined = orig.add(&delta)?;
        let row_norm = combined
            .square()?
            .sum_dim(1, true)?
            .add_scalar(self.eps)?
            .sqrt()?;
        let w_eff = combined.div(&row_norm)?.mul(&self.magnitude.data())?;
        st.unmerged_base = Some(orig);
        self.w_base.set_data(w_eff);
        st.merged = true;
        Ok(())
    }

    /// Reverses [`Self::merge_into_base`], restoring the exact pre-merge `w_base` so training or
    /// adapter swapping can resume with zero drift.
    ///
    /// # Errors
    /// Propagates mutex errors.
    pub fn unmerge_from_base(&mut self) -> Result<()> {
        let mut st = self.merge_state.lock().map_err(|_| {
            crate::error::NnError::InvalidModule("DoraLinearLayer merge_state poisoned".to_owned())
        })?;
        if !st.merged {
            return Ok(());
        }
        if let Some(orig) = st.unmerged_base.take() {
            self.w_base.set_data(orig);
        }
        st.merged = false;
        Ok(())
    }

    /// Forward pass `[..., in_features] -> [..., out_features]`. Dispatches a single linear
    /// projection when merged (inference / `no_grad`), or differentiable [`dora_linear`] when
    /// unmerged.
    ///
    /// # Errors
    /// Returns [`crate::error::NnError::InvalidModule`] if called while merged with autograd
    /// enabled and trainable DoRA adapters (call [`Self::unmerge_from_base`] before training),
    /// or propagates autograd errors.
    pub fn forward(&self, x: &Variable<B>) -> Result<Variable<B>> {
        let bias_var = self.bias.as_ref().map(Parameter::var);
        if self.is_merged() {
            if tensa_autograd::is_grad_enabled()
                && (self.lora_a.requires_grad()
                    || self.lora_b.requires_grad()
                    || self.magnitude.requires_grad())
            {
                return Err(crate::error::NnError::InvalidModule(
                    "cannot run training forward on merged DoraLinearLayer; call \
                     unmerge_from_base() or wrap in no_grad()"
                        .to_owned(),
                ));
            }
            return Ok(x.linear(&self.w_base.var(), bias_var.as_ref())?);
        }
        Ok(dora_linear(
            x,
            &self.w_base.var(),
            &self.lora_a.var(),
            &self.lora_b.var(),
            &self.magnitude.var(),
            self.scaling,
            bias_var.as_ref(),
            self.eps,
        )?)
    }
}

impl<B: PrimBackend> Module<B> for DoraLinearLayer<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        out.insert(join_prefix(prefix, "w_base"), self.w_base.clone());
        if let Some(ref b) = self.bias {
            out.insert(join_prefix(prefix, "bias"), b.clone());
        }
        out.insert(join_prefix(prefix, "lora_a"), self.lora_a.clone());
        out.insert(join_prefix(prefix, "lora_b"), self.lora_b.clone());
        out.insert(join_prefix(prefix, "magnitude"), self.magnitude.clone());
    }

    fn state_dict(&self) -> crate::module::StateDict<B> {
        let st = self
            .merge_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut sd = BTreeMap::new();
        // Always serialize unmerged `w_base` so reloading into a fresh DoraLinearLayer never
        // double-applies DoRA on top of `W_eff`.
        let base_t = if st.merged
            && let Some(ref orig) = st.unmerged_base
        {
            orig.clone()
        } else {
            self.w_base.data()
        };
        sd.insert("w_base".to_owned(), base_t);
        if let Some(ref b) = self.bias {
            sd.insert("bias".to_owned(), b.data());
        }
        sd.insert("lora_a".to_owned(), self.lora_a.data());
        sd.insert("lora_b".to_owned(), self.lora_b.data());
        sd.insert("magnitude".to_owned(), self.magnitude.data());
        sd
    }

    fn load_state_dict(&self, state: &crate::module::StateDict<B>, strict: bool) -> Result<()> {
        let mut st = self.merge_state.lock().map_err(|_| {
            crate::error::NnError::InvalidModule("DoraLinearLayer merge_state poisoned".to_owned())
        })?;
        let mut params = BTreeMap::new();
        self.named_parameters("", &mut params);
        if strict {
            for key in state.keys() {
                if !params.contains_key(key) {
                    return Err(crate::error::NnError::InvalidModule(format!(
                        "unexpected key '{key}' in DoraLinearLayer state_dict"
                    )));
                }
            }
        }
        for (key, param) in &params {
            match state.get(key) {
                Some(t) => {
                    if t.dims() != param.shape().dims() {
                        return Err(crate::error::NnError::InvalidModule(format!(
                            "DoraLinearLayer state_dict shape mismatch for '{key}': expected \
                             {:?}, got {:?}",
                            param.shape().dims(),
                            t.dims()
                        )));
                    }
                    param.set_data(t.clone());
                }
                None if strict => {
                    return Err(crate::error::NnError::InvalidModule(format!(
                        "missing key '{key}' in DoraLinearLayer state_dict"
                    )));
                }
                None => {}
            }
        }
        // Reset merge state so newly loaded adapters take effect cleanly and no stale snapshot
        // can overwrite `w_base`.
        st.merged = false;
        st.unmerged_base = None;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use tensa_cpu::CpuContext;

    use super::*;

    #[test]
    fn test_lora_linear_merge_and_unmerge_match_exact_forward() -> Result<()> {
        let dev = Device::new(Arc::new(CpuContext::new()))?;
        let mut layer = LoraLinear::new(
            &dev,
            16,
            12,
            true,
            LoraConfig {
                rank: 4,
                alpha: 8.0,
            },
        )?;
        // Set non-zero B so LoRA delta is active
        layer
            .lora_b
            .as_ref()
            .expect("lora_b")
            .set_data(Tensor::rand_range(&dev, [12, 4], -0.2, 0.2)?);
        let x = Variable::constant(Tensor::rand_range(&dev, [2, 5, 16], -1.0, 1.0)?);
        let y_unmerged = layer.forward(&x)?.data().to_vec_f32()?;

        layer.merge_into_base()?;
        assert!(layer.is_merged());
        let y_merged = layer.forward(&x)?.data().to_vec_f32()?;
        for (a, b) in y_unmerged.iter().zip(y_merged.iter()) {
            assert!((a - b).abs() < 1e-4, "merged mismatch: {a} vs {b}");
        }

        // Cloned layers share underlying Parameter storage and must observe the same merge state.
        let mut cloned = layer.clone();
        assert!(cloned.is_merged());
        cloned.merge_into_base()?; // idempotent no-op across clones
        let y_cloned = cloned.forward(&x)?.data().to_vec_f32()?;
        for (a, b) in y_unmerged.iter().zip(y_cloned.iter()) {
            assert!((a - b).abs() < 1e-4, "cloned merged mismatch: {a} vs {b}");
        }

        cloned.unmerge_from_base()?;
        assert!(!layer.is_merged());
        assert!(!cloned.is_merged());
        let y_restored = layer.forward(&x)?.data().to_vec_f32()?;
        for (a, b) in y_unmerged.iter().zip(y_restored.iter()) {
            assert!((a - b).abs() < 1e-4, "unmerged mismatch: {a} vs {b}");
        }
        Ok(())
    }

    #[test]
    fn test_dora_linear_merge_and_unmerge_match_exact_forward() -> Result<()> {
        let dev = Device::new(Arc::new(CpuContext::new()))?;
        let base_w = Tensor::rand_range(&dev, [12, 16], -0.5, 0.5)?;
        let bias = Tensor::rand_range(&dev, [12], -0.1, 0.1)?;
        let mut layer = DoraLinearLayer::from_base_weight_and_bias(base_w, Some(bias), 4, 8.0)?;
        layer
            .lora_b
            .set_data(Tensor::rand_range(&dev, [12, 4], -0.2, 0.2)?);
        let x = Variable::constant(Tensor::rand_range(&dev, [2, 5, 16], -1.0, 1.0)?);
        let y_unmerged = layer.forward(&x)?.data().to_vec_f32()?;

        layer.merge_into_base()?;
        assert!(layer.is_merged());
        // Training forward while merged must fail loudly rather than silently dropping adapter
        // grads.
        assert!(layer.forward(&x).is_err());

        // Inference (`no_grad`) forward on merged layer matches unmerged DoRA exactly.
        let y_merged = tensa_autograd::no_grad(|| layer.forward(&x))?
            .data()
            .to_vec_f32()?;
        for (a, b) in y_unmerged.iter().zip(y_merged.iter()) {
            assert!((a - b).abs() < 1e-4, "DoRA merged mismatch: {a} vs {b}");
        }

        // Exporting `state_dict()` while merged preserves unmerged `w_base` (no double-merge).
        let sd = layer.state_dict();
        let reloaded = DoraLinearLayer::from_base_weight_and_bias(
            Tensor::zeros(&dev, [12, 16], tensa_core::DType::F32)?,
            Some(Tensor::zeros(&dev, [12], tensa_core::DType::F32)?),
            4,
            8.0,
        )?;
        reloaded.load_state_dict(&sd, true)?;
        let y_reloaded = reloaded.forward(&x)?.data().to_vec_f32()?;
        for (a, b) in y_unmerged.iter().zip(y_reloaded.iter()) {
            assert!(
                (a - b).abs() < 1e-5,
                "DoRA state_dict reload mismatch: {a} vs {b}"
            );
        }

        // Loading a state_dict into an already-merged layer resets merged flag cleanly.
        layer.load_state_dict(&sd, true)?;
        assert!(!layer.is_merged());
        let y_after_load = layer.forward(&x)?.data().to_vec_f32()?;
        for (a, b) in y_unmerged.iter().zip(y_after_load.iter()) {
            assert!((a - b).abs() < 1e-5, "DoRA post-load mismatch: {a} vs {b}");
        }

        // Re-merge and unmerge restores exact weights with zero drift.
        layer.merge_into_base()?;
        layer.unmerge_from_base()?;
        assert!(!layer.is_merged());
        let y_restored = layer.forward(&x)?.data().to_vec_f32()?;
        for (a, b) in y_unmerged.iter().zip(y_restored.iter()) {
            assert!((a - b).abs() < 1e-5, "DoRA unmerged mismatch: {a} vs {b}");
        }
        Ok(())
    }
}

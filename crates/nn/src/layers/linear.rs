//! Linear and Embedding layers (`clade:DES-504`).
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use tensa_autograd::Variable;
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
}

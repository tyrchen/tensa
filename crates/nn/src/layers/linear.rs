//! Linear and Embedding layers (`clade:DES-504`).
#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use tensa_autograd::Variable;
use tensa_tensor::{Device, PrimBackend, Tensor};

use crate::{
    error::Result,
    init,
    module::{Module, Parameter, join_prefix},
};

/// Affine linear transformation `y = x @ W^T + b` (`W: [out_features, in_features]`).
#[derive(Debug, Clone)]
pub struct Linear<B: PrimBackend> {
    /// Weight matrix `[out_features, in_features]`.
    pub weight: Parameter<B>,
    /// Optional bias vector `[out_features]`.
    pub bias: Option<Parameter<B>>,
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

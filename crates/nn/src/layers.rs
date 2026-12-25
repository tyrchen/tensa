//! Standard PyTorch neural network layers and reusable architecture blocks (`Linear`,
//! `Embedding`, `Conv1d/2d/3d`, `ConvTranspose1d/2d`, `LayerNorm`, `RmsNorm`, `GroupNorm`,
//! `BatchNorm`, `Dropout`, `MultiheadAttention`, `TransformerBlock`, `ResNetBlock`, `DiTBlock`,
//! `UNetBlock`) (`clade:DES-497`, M3-PR2).
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
};

use tensa_autograd::{
    Conv1dConfig, Conv2dConfig, Conv3dConfig, Variable, batch_norm, conv_transpose1d,
    conv_transpose2d, conv1d, conv2d, conv3d, group_norm, layer_norm, rms_norm, sdpa_general,
};
use tensa_core::DType;
use tensa_tensor::{Device, PrimBackend, Tensor};

use crate::{
    error::{NnError, Result},
    init,
    module::{Module, Parameter, StateDict, join_prefix},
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

/// 1D convolution layer.
#[derive(Debug, Clone)]
pub struct Conv1d<B: PrimBackend> {
    /// Weight `[c_out, c_in / groups, k]`.
    pub weight: Parameter<B>,
    /// Optional bias `[c_out]`.
    pub bias: Option<Parameter<B>>,
    /// Stride, padding, dilation, groups.
    pub cfg: Conv1dConfig,
}

impl<B: PrimBackend> Conv1d<B> {
    /// Creates a Kaiming-initialized [`Conv1d`] layer.
    ///
    /// # Errors
    /// Propagates allocation/RNG errors.
    pub fn new(
        dev: &Device<B>,
        c_in: usize,
        c_out: usize,
        kernel: usize,
        cfg: Conv1dConfig,
        use_bias: bool,
    ) -> Result<Self> {
        let w = init::kaiming_uniform(
            dev,
            [c_out, c_in / cfg.groups.max(1), kernel],
            5.0_f32.sqrt(),
        )?;
        let bias = if use_bias {
            Some(Parameter::new(init::zeros(dev, [c_out])?))
        } else {
            None
        };
        Ok(Self {
            weight: Parameter::new(w),
            bias,
            cfg,
        })
    }

    /// Forward pass `[N, C_in, L] -> [N, C_out, L_out]`.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn forward(&self, x: &Variable<B>) -> Result<Variable<B>> {
        let b_v = self.bias.as_ref().map(Parameter::var);
        Ok(conv1d(x, &self.weight.var(), b_v.as_ref(), self.cfg)?)
    }
}

impl<B: PrimBackend> Module<B> for Conv1d<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        out.insert(join_prefix(prefix, "weight"), self.weight.clone());
        if let Some(ref b) = self.bias {
            out.insert(join_prefix(prefix, "bias"), b.clone());
        }
    }
}

/// 2D convolution layer.
#[derive(Debug, Clone)]
pub struct Conv2d<B: PrimBackend> {
    /// Weight `[c_out, c_in / groups, kh, kw]`.
    pub weight: Parameter<B>,
    /// Optional bias `[c_out]`.
    pub bias: Option<Parameter<B>>,
    /// Stride, padding, dilation, groups.
    pub cfg: Conv2dConfig,
}

impl<B: PrimBackend> Conv2d<B> {
    /// Creates a Kaiming-initialized [`Conv2d`] layer.
    ///
    /// # Errors
    /// Propagates allocation/RNG errors.
    pub fn new(
        dev: &Device<B>,
        c_in: usize,
        c_out: usize,
        kernel: (usize, usize),
        cfg: Conv2dConfig,
        use_bias: bool,
    ) -> Result<Self> {
        let w = init::kaiming_uniform(
            dev,
            [c_out, c_in / cfg.groups.max(1), kernel.0, kernel.1],
            5.0_f32.sqrt(),
        )?;
        let bias = if use_bias {
            Some(Parameter::new(init::zeros(dev, [c_out])?))
        } else {
            None
        };
        Ok(Self {
            weight: Parameter::new(w),
            bias,
            cfg,
        })
    }

    /// Forward pass `[N, C_in, H, W] -> [N, C_out, H_out, W_out]`.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn forward(&self, x: &Variable<B>) -> Result<Variable<B>> {
        let b_v = self.bias.as_ref().map(Parameter::var);
        Ok(conv2d(x, &self.weight.var(), b_v.as_ref(), self.cfg)?)
    }
}

impl<B: PrimBackend> Module<B> for Conv2d<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        out.insert(join_prefix(prefix, "weight"), self.weight.clone());
        if let Some(ref b) = self.bias {
            out.insert(join_prefix(prefix, "bias"), b.clone());
        }
    }
}

/// 3D convolution layer (Video VAE / DiT).
#[derive(Debug, Clone)]
pub struct Conv3d<B: PrimBackend> {
    /// Weight `[c_out, c_in / groups, kd, kh, kw]`.
    pub weight: Parameter<B>,
    /// Optional bias `[c_out]`.
    pub bias: Option<Parameter<B>>,
    /// Stride, padding, dilation, groups.
    pub cfg: Conv3dConfig,
}

impl<B: PrimBackend> Conv3d<B> {
    /// Creates a Kaiming-initialized [`Conv3d`] layer.
    ///
    /// # Errors
    /// Propagates allocation/RNG errors.
    pub fn new(
        dev: &Device<B>,
        c_in: usize,
        c_out: usize,
        kernel: (usize, usize, usize),
        cfg: Conv3dConfig,
        use_bias: bool,
    ) -> Result<Self> {
        let w = init::kaiming_uniform(
            dev,
            [
                c_out,
                c_in / cfg.groups.max(1),
                kernel.0,
                kernel.1,
                kernel.2,
            ],
            5.0_f32.sqrt(),
        )?;
        let bias = if use_bias {
            Some(Parameter::new(init::zeros(dev, [c_out])?))
        } else {
            None
        };
        Ok(Self {
            weight: Parameter::new(w),
            bias,
            cfg,
        })
    }

    /// Forward pass `[N, C_in, D, H, W] -> [N, C_out, D_out, H_out, W_out]`.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn forward(&self, x: &Variable<B>) -> Result<Variable<B>> {
        let b_v = self.bias.as_ref().map(Parameter::var);
        Ok(conv3d(x, &self.weight.var(), b_v.as_ref(), self.cfg)?)
    }
}

impl<B: PrimBackend> Module<B> for Conv3d<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        out.insert(join_prefix(prefix, "weight"), self.weight.clone());
        if let Some(ref b) = self.bias {
            out.insert(join_prefix(prefix, "bias"), b.clone());
        }
    }
}

/// 1D transposed convolution layer (Audio Vocoders).
#[derive(Debug, Clone)]
pub struct ConvTranspose1d<B: PrimBackend> {
    /// Weight `[c_in, c_out / groups, k]`.
    pub weight: Parameter<B>,
    /// Optional bias `[c_out]`.
    pub bias: Option<Parameter<B>>,
    /// Stride, padding, dilation, groups.
    pub cfg: Conv1dConfig,
    /// Output padding.
    pub output_padding: usize,
}

impl<B: PrimBackend> ConvTranspose1d<B> {
    /// Creates a Kaiming-initialized [`ConvTranspose1d`] layer.
    ///
    /// # Errors
    /// Propagates allocation/RNG errors.
    pub fn new(
        dev: &Device<B>,
        c_in: usize,
        c_out: usize,
        kernel: usize,
        cfg: Conv1dConfig,
        output_padding: usize,
        use_bias: bool,
    ) -> Result<Self> {
        let w = init::kaiming_uniform(
            dev,
            [c_in, c_out / cfg.groups.max(1), kernel],
            5.0_f32.sqrt(),
        )?;
        let bias = if use_bias {
            Some(Parameter::new(init::zeros(dev, [c_out])?))
        } else {
            None
        };
        Ok(Self {
            weight: Parameter::new(w),
            bias,
            cfg,
            output_padding,
        })
    }

    /// Forward pass.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn forward(&self, x: &Variable<B>) -> Result<Variable<B>> {
        let b_v = self.bias.as_ref().map(Parameter::var);
        Ok(conv_transpose1d(
            x,
            &self.weight.var(),
            b_v.as_ref(),
            self.cfg,
            self.output_padding,
        )?)
    }
}

impl<B: PrimBackend> Module<B> for ConvTranspose1d<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        out.insert(join_prefix(prefix, "weight"), self.weight.clone());
        if let Some(ref b) = self.bias {
            out.insert(join_prefix(prefix, "bias"), b.clone());
        }
    }
}

/// 2D transposed convolution layer (UNet / VAE / GAN decoders).
#[derive(Debug, Clone)]
pub struct ConvTranspose2d<B: PrimBackend> {
    /// Weight `[c_in, c_out / groups, kh, kw]`.
    pub weight: Parameter<B>,
    /// Optional bias `[c_out]`.
    pub bias: Option<Parameter<B>>,
    /// Stride, padding, dilation, groups.
    pub cfg: Conv2dConfig,
    /// Output padding `(op_h, op_w)`.
    pub output_padding: (usize, usize),
}

impl<B: PrimBackend> ConvTranspose2d<B> {
    /// Creates a Kaiming-initialized [`ConvTranspose2d`] layer.
    ///
    /// # Errors
    /// Propagates allocation/RNG errors.
    pub fn new(
        dev: &Device<B>,
        c_in: usize,
        c_out: usize,
        kernel: (usize, usize),
        cfg: Conv2dConfig,
        output_padding: (usize, usize),
        use_bias: bool,
    ) -> Result<Self> {
        let w = init::kaiming_uniform(
            dev,
            [c_in, c_out / cfg.groups.max(1), kernel.0, kernel.1],
            5.0_f32.sqrt(),
        )?;
        let bias = if use_bias {
            Some(Parameter::new(init::zeros(dev, [c_out])?))
        } else {
            None
        };
        Ok(Self {
            weight: Parameter::new(w),
            bias,
            cfg,
            output_padding,
        })
    }

    /// Forward pass.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn forward(&self, x: &Variable<B>) -> Result<Variable<B>> {
        let b_v = self.bias.as_ref().map(Parameter::var);
        Ok(conv_transpose2d(
            x,
            &self.weight.var(),
            b_v.as_ref(),
            self.cfg,
            self.output_padding,
        )?)
    }
}

impl<B: PrimBackend> Module<B> for ConvTranspose2d<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        out.insert(join_prefix(prefix, "weight"), self.weight.clone());
        if let Some(ref b) = self.bias {
            out.insert(join_prefix(prefix, "bias"), b.clone());
        }
    }
}

/// Layer Normalization over the trailing axis.
#[derive(Debug, Clone)]
pub struct LayerNorm<B: PrimBackend> {
    /// Scale parameter `[dim]`.
    pub weight: Parameter<B>,
    /// Shift parameter `[dim]`.
    pub bias: Parameter<B>,
    /// Stability epsilon.
    pub eps: f32,
}

impl<B: PrimBackend> LayerNorm<B> {
    /// Creates a unit-scale, zero-bias [`LayerNorm`].
    ///
    /// # Errors
    /// Propagates allocation errors.
    pub fn new(dev: &Device<B>, dim: usize, eps: f32) -> Result<Self> {
        Ok(Self {
            weight: Parameter::new(init::ones(dev, [dim])?),
            bias: Parameter::new(init::zeros(dev, [dim])?),
            eps,
        })
    }

    /// Forward pass.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn forward(&self, x: &Variable<B>) -> Result<Variable<B>> {
        Ok(layer_norm(
            x,
            Some(&self.weight.var()),
            Some(&self.bias.var()),
            self.eps,
        )?)
    }
}

impl<B: PrimBackend> Module<B> for LayerNorm<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        out.insert(join_prefix(prefix, "weight"), self.weight.clone());
        out.insert(join_prefix(prefix, "bias"), self.bias.clone());
    }
}

/// RMS Normalization over the trailing axis.
#[derive(Debug, Clone)]
pub struct RmsNorm<B: PrimBackend> {
    /// Scale parameter `[dim]`.
    pub weight: Parameter<B>,
    /// Stability epsilon.
    pub eps: f32,
}

impl<B: PrimBackend> RmsNorm<B> {
    /// Creates a unit-scale [`RmsNorm`].
    ///
    /// # Errors
    /// Propagates allocation errors.
    pub fn new(dev: &Device<B>, dim: usize, eps: f32) -> Result<Self> {
        Ok(Self {
            weight: Parameter::new(init::ones(dev, [dim])?),
            eps,
        })
    }

    /// Forward pass.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn forward(&self, x: &Variable<B>) -> Result<Variable<B>> {
        Ok(rms_norm(x, Some(&self.weight.var()), self.eps)?)
    }
}

impl<B: PrimBackend> Module<B> for RmsNorm<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        out.insert(join_prefix(prefix, "weight"), self.weight.clone());
    }
}

/// Group Normalization over `[N, C, ...]`.
#[derive(Debug, Clone)]
pub struct GroupNorm<B: PrimBackend> {
    /// Number of groups dividing `num_channels`.
    pub num_groups: usize,
    /// Per-channel scale `[C]`.
    pub weight: Parameter<B>,
    /// Per-channel bias `[C]`.
    pub bias: Parameter<B>,
    /// Stability epsilon.
    pub eps: f32,
}

impl<B: PrimBackend> GroupNorm<B> {
    /// Creates a [`GroupNorm`] layer.
    ///
    /// # Errors
    /// Propagates allocation errors.
    pub fn new(dev: &Device<B>, num_groups: usize, num_channels: usize, eps: f32) -> Result<Self> {
        Ok(Self {
            num_groups,
            weight: Parameter::new(init::ones(dev, [num_channels])?),
            bias: Parameter::new(init::zeros(dev, [num_channels])?),
            eps,
        })
    }

    /// Forward pass.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn forward(&self, x: &Variable<B>) -> Result<Variable<B>> {
        Ok(group_norm(
            x,
            self.num_groups,
            Some(&self.weight.var()),
            Some(&self.bias.var()),
            self.eps,
        )?)
    }
}

impl<B: PrimBackend> Module<B> for GroupNorm<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        out.insert(join_prefix(prefix, "weight"), self.weight.clone());
        out.insert(join_prefix(prefix, "bias"), self.bias.clone());
    }
}

/// N-D Batch Normalization (`[N, C, ...]`) with persistent `running_mean` & `running_var` buffers.
#[derive(Debug, Clone)]
pub struct BatchNorm<B: PrimBackend> {
    /// Scale `[C]`.
    pub weight: Parameter<B>,
    /// Bias `[C]`.
    pub bias: Parameter<B>,
    running_mean: Arc<Mutex<Tensor<B>>>,
    running_var: Arc<Mutex<Tensor<B>>>,
    training: Arc<AtomicBool>,
    /// EMA momentum (PyTorch default `0.1`).
    pub momentum: f32,
    /// Stability epsilon.
    pub eps: f32,
}

impl<B: PrimBackend> BatchNorm<B> {
    /// Creates a [`BatchNorm`] layer initialized with `running_mean = 0`, `running_var = 1`.
    ///
    /// # Errors
    /// Propagates allocation errors.
    pub fn new(dev: &Device<B>, num_features: usize, momentum: f32, eps: f32) -> Result<Self> {
        Ok(Self {
            weight: Parameter::new(init::ones(dev, [num_features])?),
            bias: Parameter::new(init::zeros(dev, [num_features])?),
            running_mean: Arc::new(Mutex::new(Tensor::zeros(dev, [num_features], DType::F32)?)),
            running_var: Arc::new(Mutex::new(Tensor::ones(dev, [num_features], DType::F32)?)),
            training: Arc::new(AtomicBool::new(true)),
            momentum,
            eps,
        })
    }

    /// Forward pass.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn forward(&self, x: &Variable<B>) -> Result<Variable<B>> {
        let mut rm = self
            .running_mean
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut rv = self
            .running_var
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let is_train = self.training.load(Ordering::Relaxed);
        Ok(batch_norm(
            x,
            &mut rm,
            &mut rv,
            Some(&self.weight.var()),
            Some(&self.bias.var()),
            is_train,
            self.momentum,
            self.eps,
        )?)
    }
}

impl<B: PrimBackend> Module<B> for BatchNorm<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        out.insert(join_prefix(prefix, "weight"), self.weight.clone());
        out.insert(join_prefix(prefix, "bias"), self.bias.clone());
    }

    fn named_buffers(&self, prefix: &str, out: &mut BTreeMap<String, Tensor<B>>) {
        let rm = self
            .running_mean
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        let rv = self
            .running_var
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        out.insert(join_prefix(prefix, "running_mean"), rm);
        out.insert(join_prefix(prefix, "running_var"), rv);
    }

    fn load_buffers(&self, prefix: &str, state: &StateDict<B>) -> Result<()> {
        if let Some(rm) = state.get(&join_prefix(prefix, "running_mean")) {
            *self
                .running_mean
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = rm.clone();
        }
        if let Some(rv) = state.get(&join_prefix(prefix, "running_var")) {
            *self
                .running_var
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = rv.clone();
        }
        Ok(())
    }

    fn set_training(&self, training: bool) {
        self.training.store(training, Ordering::Relaxed);
    }
}

/// Inverted Dropout module with deterministic Philox-4x32-10 PRNG checkpointing.
#[derive(Debug, Clone)]
pub struct Dropout {
    /// Drop probability in `[0, 1)`.
    pub prob: f32,
    training: Arc<AtomicBool>,
}

impl Dropout {
    /// Creates a [`Dropout`] layer (initially in training mode).
    #[must_use]
    pub fn new(prob: f32) -> Self {
        Self {
            prob,
            training: Arc::new(AtomicBool::new(true)),
        }
    }

    /// Forward pass.
    ///
    /// # Errors
    /// Propagates RNG/execution errors.
    pub fn forward<B: PrimBackend>(&self, x: &Variable<B>) -> Result<Variable<B>> {
        Ok(x.dropout(self.prob, self.training.load(Ordering::Relaxed))?)
    }

    /// Toggles training vs eval mode.
    pub fn set_training(&self, training: bool) {
        self.training.store(training, Ordering::Relaxed);
    }
}

/// Multi-Head / Grouped-Query Self- or Cross-Attention (`[B, S, D]`).
#[derive(Debug, Clone)]
pub struct MultiheadAttention<B: PrimBackend> {
    /// Query projection.
    pub q_proj: Linear<B>,
    /// Key projection.
    pub k_proj: Linear<B>,
    /// Value projection.
    pub v_proj: Linear<B>,
    /// Output projection.
    pub o_proj: Linear<B>,
    /// Query head count.
    pub num_heads: usize,
    /// KV head count (GQA when `num_kv_heads < num_heads`).
    pub num_kv_heads: usize,
    /// Per-head dimension.
    pub head_dim: usize,
}

impl<B: PrimBackend> MultiheadAttention<B> {
    /// Constructs a [`MultiheadAttention`] layer.
    ///
    /// # Errors
    /// Returns [`NnError::InvalidModule`] if dimensions are incompatible.
    pub fn new(
        dev: &Device<B>,
        embed_dim: usize,
        num_heads: usize,
        num_kv_heads: usize,
        use_bias: bool,
    ) -> Result<Self> {
        if num_heads == 0
            || num_kv_heads == 0
            || !embed_dim.is_multiple_of(num_heads)
            || !num_heads.is_multiple_of(num_kv_heads)
        {
            return Err(NnError::InvalidModule(format!(
                "invalid MHA dims: embed_dim={embed_dim}, num_heads={num_heads}, \
                 num_kv_heads={num_kv_heads}"
            )));
        }
        let head_dim = embed_dim / num_heads;
        Ok(Self {
            q_proj: Linear::new(dev, embed_dim, num_heads * head_dim, use_bias)?,
            k_proj: Linear::new(dev, embed_dim, num_kv_heads * head_dim, use_bias)?,
            v_proj: Linear::new(dev, embed_dim, num_kv_heads * head_dim, use_bias)?,
            o_proj: Linear::new(dev, num_heads * head_dim, embed_dim, use_bias)?,
            num_heads,
            num_kv_heads,
            head_dim,
        })
    }

    /// Forward pass (`x: [B, S, D]`).
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn forward(
        &self,
        x: &Variable<B>,
        attn_bias: Option<&Variable<B>>,
        is_causal: bool,
    ) -> Result<Variable<B>> {
        let (b, s, _) = (x.dims()[0], x.dims()[1], x.dims()[2]);
        let q = self
            .q_proj
            .forward(x)?
            .reshape([b, s, self.num_heads, self.head_dim])?
            .transpose(1, 2)?;
        let k = self
            .k_proj
            .forward(x)?
            .reshape([b, s, self.num_kv_heads, self.head_dim])?
            .transpose(1, 2)?;
        let v = self
            .v_proj
            .forward(x)?
            .reshape([b, s, self.num_kv_heads, self.head_dim])?
            .transpose(1, 2)?;
        let ctx = sdpa_general(&q, &k, &v, attn_bias, is_causal, None)?
            .transpose(1, 2)?
            .reshape([b, s, self.num_heads * self.head_dim])?;
        self.o_proj.forward(&ctx)
    }
}

impl<B: PrimBackend> Module<B> for MultiheadAttention<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.q_proj
            .named_parameters(&join_prefix(prefix, "q_proj"), out);
        self.k_proj
            .named_parameters(&join_prefix(prefix, "k_proj"), out);
        self.v_proj
            .named_parameters(&join_prefix(prefix, "v_proj"), out);
        self.o_proj
            .named_parameters(&join_prefix(prefix, "o_proj"), out);
    }
}

/// Pre-RMSNorm Transformer block with GQA Attention + SwiGLU MLP + residual connections.
#[derive(Debug, Clone)]
pub struct TransformerBlock<B: PrimBackend> {
    /// Pre-attention RMSNorm.
    pub attn_norm: RmsNorm<B>,
    /// Multi-head / GQA attention.
    pub attn: MultiheadAttention<B>,
    /// Pre-MLP RMSNorm.
    pub mlp_norm: RmsNorm<B>,
    /// SwiGLU gate projection.
    pub gate_proj: Linear<B>,
    /// SwiGLU up projection.
    pub up_proj: Linear<B>,
    /// SwiGLU down projection.
    pub down_proj: Linear<B>,
}

impl<B: PrimBackend> TransformerBlock<B> {
    /// Constructs a modern LLM [`TransformerBlock`].
    ///
    /// # Errors
    /// Propagates allocation/dimension errors.
    pub fn new(
        dev: &Device<B>,
        embed_dim: usize,
        num_heads: usize,
        num_kv_heads: usize,
        mlp_dim: usize,
        eps: f32,
    ) -> Result<Self> {
        Ok(Self {
            attn_norm: RmsNorm::new(dev, embed_dim, eps)?,
            attn: MultiheadAttention::new(dev, embed_dim, num_heads, num_kv_heads, false)?,
            mlp_norm: RmsNorm::new(dev, embed_dim, eps)?,
            gate_proj: Linear::new(dev, embed_dim, mlp_dim, false)?,
            up_proj: Linear::new(dev, embed_dim, mlp_dim, false)?,
            down_proj: Linear::new(dev, mlp_dim, embed_dim, false)?,
        })
    }

    /// Forward pass (`x: [B, S, D]`).
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn forward(&self, x: &Variable<B>, is_causal: bool) -> Result<Variable<B>> {
        let h = x.add(
            &self
                .attn
                .forward(&self.attn_norm.forward(x)?, None, is_causal)?,
        )?;
        let n = self.mlp_norm.forward(&h)?;
        let mlp = self.down_proj.forward(
            &self
                .gate_proj
                .forward(&n)?
                .silu()?
                .mul(&self.up_proj.forward(&n)?)?,
        )?;
        Ok(h.add(&mlp)?)
    }
}

impl<B: PrimBackend> Module<B> for TransformerBlock<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.attn_norm
            .named_parameters(&join_prefix(prefix, "attn_norm"), out);
        self.attn
            .named_parameters(&join_prefix(prefix, "attn"), out);
        self.mlp_norm
            .named_parameters(&join_prefix(prefix, "mlp_norm"), out);
        self.gate_proj
            .named_parameters(&join_prefix(prefix, "gate_proj"), out);
        self.up_proj
            .named_parameters(&join_prefix(prefix, "up_proj"), out);
        self.down_proj
            .named_parameters(&join_prefix(prefix, "down_proj"), out);
    }
}

/// 2D Vision Residual Block (`GroupNorm -> SiLU -> Conv2d -> GroupNorm -> SiLU -> Conv2d + skip`).
#[derive(Debug, Clone)]
pub struct ResNetBlock<B: PrimBackend> {
    /// First GroupNorm.
    pub norm1: GroupNorm<B>,
    /// First 3×3 Conv2d.
    pub conv1: Conv2d<B>,
    /// Second GroupNorm.
    pub norm2: GroupNorm<B>,
    /// Second 3×3 Conv2d.
    pub conv2: Conv2d<B>,
    /// Optional 1×1 channel-projection skip connection.
    pub skip: Option<Conv2d<B>>,
}

impl<B: PrimBackend> ResNetBlock<B> {
    /// Constructs a [`ResNetBlock`].
    ///
    /// # Errors
    /// Propagates allocation errors.
    pub fn new(dev: &Device<B>, c_in: usize, c_out: usize, num_groups: usize) -> Result<Self> {
        let cfg3 = Conv2dConfig {
            stride: (1, 1),
            padding: (1, 1),
            dilation: (1, 1),
            groups: 1,
        };
        let skip = if c_in != c_out {
            Some(Conv2d::new(
                dev,
                c_in,
                c_out,
                (1, 1),
                Conv2dConfig::default(),
                true,
            )?)
        } else {
            None
        };
        Ok(Self {
            norm1: GroupNorm::new(dev, num_groups.min(c_in), c_in, 1e-5)?,
            conv1: Conv2d::new(dev, c_in, c_out, (3, 3), cfg3, true)?,
            norm2: GroupNorm::new(dev, num_groups.min(c_out), c_out, 1e-5)?,
            conv2: Conv2d::new(dev, c_out, c_out, (3, 3), cfg3, true)?,
            skip,
        })
    }

    /// Forward pass (`x: [N, C_in, H, W] -> [N, C_out, H, W]`).
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn forward(&self, x: &Variable<B>) -> Result<Variable<B>> {
        let h = self.conv1.forward(&self.norm1.forward(x)?.silu()?)?;
        let h = self.conv2.forward(&self.norm2.forward(&h)?.silu()?)?;
        let res = match &self.skip {
            Some(s) => s.forward(x)?,
            None => x.clone(),
        };
        Ok(h.add(&res)?)
    }
}

impl<B: PrimBackend> Module<B> for ResNetBlock<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.norm1
            .named_parameters(&join_prefix(prefix, "norm1"), out);
        self.conv1
            .named_parameters(&join_prefix(prefix, "conv1"), out);
        self.norm2
            .named_parameters(&join_prefix(prefix, "norm2"), out);
        self.conv2
            .named_parameters(&join_prefix(prefix, "conv2"), out);
        if let Some(ref s) = self.skip {
            s.named_parameters(&join_prefix(prefix, "skip"), out);
        }
    }
}

/// Diffusion Transformer (DiT / FLUX) block with adaLN-Zero conditioning (`shift/scale/gate`
/// produced from timestep/class embedding `c: [B, D]`).
#[derive(Debug, Clone)]
pub struct DiTBlock<B: PrimBackend> {
    /// Pre-attention LayerNorm.
    pub norm1: LayerNorm<B>,
    /// Self-attention.
    pub attn: MultiheadAttention<B>,
    /// Pre-MLP LayerNorm.
    pub norm2: LayerNorm<B>,
    /// MLP fc1.
    pub mlp_fc1: Linear<B>,
    /// MLP fc2.
    pub mlp_fc2: Linear<B>,
    /// adaLN-Zero modulation producing `[shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp,
    /// gate_mlp]`.
    pub adaln: Linear<B>,
    embed_dim: usize,
}

impl<B: PrimBackend> DiTBlock<B> {
    /// Constructs a zero-initialized-gate [`DiTBlock`].
    ///
    /// # Errors
    /// Propagates allocation errors.
    pub fn new(
        dev: &Device<B>,
        embed_dim: usize,
        num_heads: usize,
        mlp_dim: usize,
    ) -> Result<Self> {
        let adaln = Linear::new(dev, embed_dim, 6 * embed_dim, true)?;
        // adaLN-Zero: zero-init modulation so block starts as identity!
        adaln
            .weight
            .set_data(init::zeros(dev, [6 * embed_dim, embed_dim])?);
        if let Some(ref b) = adaln.bias {
            b.set_data(init::zeros(dev, [6 * embed_dim])?);
        }
        Ok(Self {
            norm1: LayerNorm::new(dev, embed_dim, 1e-6)?,
            attn: MultiheadAttention::new(dev, embed_dim, num_heads, num_heads, true)?,
            norm2: LayerNorm::new(dev, embed_dim, 1e-6)?,
            mlp_fc1: Linear::new(dev, embed_dim, mlp_dim, true)?,
            mlp_fc2: Linear::new(dev, mlp_dim, embed_dim, true)?,
            adaln,
            embed_dim,
        })
    }

    /// Forward pass (`x: [B, S, D]`, `cond: [B, D]`).
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn forward(&self, x: &Variable<B>, cond: &Variable<B>) -> Result<Variable<B>> {
        let d = self.embed_dim;
        let mod_all = self.adaln.forward(&cond.silu()?)?.unsqueeze(1)?; // [B, 1, 6*D]
        let shift_msa = mod_all.narrow(-1, 0, d)?;
        let scale_msa = mod_all.narrow(-1, d, d)?;
        let gate_msa = mod_all.narrow(-1, 2 * d, d)?;
        let shift_mlp = mod_all.narrow(-1, 3 * d, d)?;
        let scale_mlp = mod_all.narrow(-1, 4 * d, d)?;
        let gate_mlp = mod_all.narrow(-1, 5 * d, d)?;

        let n1 = self
            .norm1
            .forward(x)?
            .mul(&scale_msa.add_scalar(1.0)?)?
            .add(&shift_msa)?;
        let h = x.add(&gate_msa.mul(&self.attn.forward(&n1, None, false)?)?)?;

        let n2 = self
            .norm2
            .forward(&h)?
            .mul(&scale_mlp.add_scalar(1.0)?)?
            .add(&shift_mlp)?;
        let mlp = self.mlp_fc2.forward(&self.mlp_fc1.forward(&n2)?.gelu()?)?;
        Ok(h.add(&gate_mlp.mul(&mlp)?)?)
    }
}

impl<B: PrimBackend> Module<B> for DiTBlock<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.norm1
            .named_parameters(&join_prefix(prefix, "norm1"), out);
        self.attn
            .named_parameters(&join_prefix(prefix, "attn"), out);
        self.norm2
            .named_parameters(&join_prefix(prefix, "norm2"), out);
        self.mlp_fc1
            .named_parameters(&join_prefix(prefix, "mlp_fc1"), out);
        self.mlp_fc2
            .named_parameters(&join_prefix(prefix, "mlp_fc2"), out);
        self.adaln
            .named_parameters(&join_prefix(prefix, "adaln"), out);
    }
}

/// Time-conditioned 2D Diffusion UNet residual block (`x: [N, C_in, H, W]`, `t_emb: [N, T_dim]`).
#[derive(Debug, Clone)]
pub struct UNetBlock<B: PrimBackend> {
    /// First GroupNorm.
    pub norm1: GroupNorm<B>,
    /// First 3×3 Conv2d.
    pub conv1: Conv2d<B>,
    /// Time embedding projection `[c_out, t_dim]`.
    pub time_proj: Linear<B>,
    /// Second GroupNorm.
    pub norm2: GroupNorm<B>,
    /// Second 3×3 Conv2d.
    pub conv2: Conv2d<B>,
    /// Optional 1×1 residual channel projection.
    pub skip: Option<Conv2d<B>>,
}

impl<B: PrimBackend> UNetBlock<B> {
    /// Constructs a time-conditioned [`UNetBlock`].
    ///
    /// # Errors
    /// Propagates allocation errors.
    pub fn new(
        dev: &Device<B>,
        c_in: usize,
        c_out: usize,
        t_dim: usize,
        num_groups: usize,
    ) -> Result<Self> {
        let cfg3 = Conv2dConfig {
            stride: (1, 1),
            padding: (1, 1),
            dilation: (1, 1),
            groups: 1,
        };
        let skip = if c_in != c_out {
            Some(Conv2d::new(
                dev,
                c_in,
                c_out,
                (1, 1),
                Conv2dConfig::default(),
                true,
            )?)
        } else {
            None
        };
        Ok(Self {
            norm1: GroupNorm::new(dev, num_groups.min(c_in), c_in, 1e-5)?,
            conv1: Conv2d::new(dev, c_in, c_out, (3, 3), cfg3, true)?,
            time_proj: Linear::new(dev, t_dim, c_out, true)?,
            norm2: GroupNorm::new(dev, num_groups.min(c_out), c_out, 1e-5)?,
            conv2: Conv2d::new(dev, c_out, c_out, (3, 3), cfg3, true)?,
            skip,
        })
    }

    /// Forward pass (`x: [N, C_in, H, W]`, `t_emb: [N, T_dim]`).
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn forward(&self, x: &Variable<B>, t_emb: &Variable<B>) -> Result<Variable<B>> {
        let h = self.conv1.forward(&self.norm1.forward(x)?.silu()?)?;
        let t_add = self
            .time_proj
            .forward(&t_emb.silu()?)?
            .unsqueeze(-1)?
            .unsqueeze(-1)?;
        let h = h.add(&t_add)?;
        let h = self.conv2.forward(&self.norm2.forward(&h)?.silu()?)?;
        let res = match &self.skip {
            Some(s) => s.forward(x)?,
            None => x.clone(),
        };
        Ok(h.add(&res)?)
    }
}

impl<B: PrimBackend> Module<B> for UNetBlock<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.norm1
            .named_parameters(&join_prefix(prefix, "norm1"), out);
        self.conv1
            .named_parameters(&join_prefix(prefix, "conv1"), out);
        self.time_proj
            .named_parameters(&join_prefix(prefix, "time_proj"), out);
        self.norm2
            .named_parameters(&join_prefix(prefix, "norm2"), out);
        self.conv2
            .named_parameters(&join_prefix(prefix, "conv2"), out);
        if let Some(ref s) = self.skip {
            s.named_parameters(&join_prefix(prefix, "skip"), out);
        }
    }
}

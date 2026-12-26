//! High-level reusable architecture blocks (`TransformerBlock`, `ResNetBlock`, `DiTBlock`,
//! `UNetBlock`) (`clade:DES-504`).
#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use tensa_autograd::{Conv2dConfig, Variable, gelu_mlp_bias, swiglu_mlp};
use tensa_core::DType;
use tensa_tensor::{Device, PrimBackend};

use super::{Conv2d, GroupNorm, LayerNorm, Linear, MultiheadAttention, RmsNorm};
use crate::{
    error::Result,
    init,
    module::{Module, Parameter, join_prefix},
};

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
        let mlp = if self.gate_proj.bias.is_none()
            && self.up_proj.bias.is_none()
            && self.down_proj.bias.is_none()
            && n.dtype() == DType::F32
        {
            swiglu_mlp(
                &n,
                &self.gate_proj.weight.var(),
                &self.up_proj.weight.var(),
                &self.down_proj.weight.var(),
            )?
        } else {
            self.down_proj.forward(&tensa_autograd::swiglu(
                &self.gate_proj.forward(&n)?,
                &self.up_proj.forward(&n)?,
            )?)?
        };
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
        let mod_all = self.adaln.forward(&cond.silu()?)?; // [B, 6*D]

        let n1 = tensa_autograd::adaln_modulate(&self.norm1.forward(x)?, &mod_all, 0, d)?;
        let h = tensa_autograd::gate_residual_add(
            x,
            &self.attn.forward(&n1, None, false)?,
            &mod_all,
            2 * d,
        )?;

        let n2 = tensa_autograd::adaln_modulate(&self.norm2.forward(&h)?, &mod_all, 3 * d, 4 * d)?;
        let mlp = if let (Some(b1), Some(b2)) = (&self.mlp_fc1.bias, &self.mlp_fc2.bias)
            && n2.dtype() == DType::F32
        {
            gelu_mlp_bias(
                &n2,
                &self.mlp_fc1.weight.var(),
                &b1.var(),
                &self.mlp_fc2.weight.var(),
                &b2.var(),
            )?
        } else {
            self.mlp_fc2.forward(&self.mlp_fc1.forward(&n2)?.gelu()?)?
        };
        Ok(tensa_autograd::gate_residual_add(
            &h,
            &mlp,
            &mod_all,
            5 * d,
        )?)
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

/// 1D Global Response Normalization (`GRN`, ConvNeXt-V2) over `[B, T, C]`:
/// `Gx = ||x||_2(dim=1)`, `Nx = Gx / (mean(Gx, dim=-1) + 1e-6)`, `y = gamma * (x * Nx) + beta + x`.
#[derive(Debug, Clone)]
pub struct GlobalResponseNorm<B: PrimBackend> {
    /// Per-channel scale `[1, 1, C]` (zero-initialized).
    pub gamma: Parameter<B>,
    /// Per-channel bias `[1, 1, C]` (zero-initialized).
    pub beta: Parameter<B>,
}

impl<B: PrimBackend> GlobalResponseNorm<B> {
    /// Creates a zero-initialized [`GlobalResponseNorm`] layer for `channels`.
    ///
    /// # Errors
    /// Propagates allocation errors.
    pub fn new(dev: &Device<B>, channels: usize) -> Result<Self> {
        Ok(Self {
            gamma: Parameter::new(init::zeros(dev, [1, 1, channels])?),
            beta: Parameter::new(init::zeros(dev, [1, 1, channels])?),
        })
    }

    /// Forward pass (`x: [B, T, C] -> [B, T, C]`).
    ///
    /// # Errors
    /// Propagates tensor/autograd execution errors.
    pub fn forward(&self, x: &Variable<B>) -> Result<Variable<B>> {
        let gx = x.square()?.sum_dim(1, true)?.add_scalar(1e-12)?.sqrt()?;
        let nx = gx.div(&gx.mean_dim(-1, true)?.add_scalar(1e-6)?)?;
        let scaled = x.mul(&nx)?.mul(&self.gamma.var())?.add(&self.beta.var())?;
        Ok(scaled.add(x)?)
    }
}

impl<B: PrimBackend> Module<B> for GlobalResponseNorm<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        out.insert(join_prefix(prefix, "gamma"), self.gamma.clone());
        out.insert(join_prefix(prefix, "beta"), self.beta.clone());
    }
}

/// 1D ConvNeXt-V2 residual block (`[B, T, D] -> [B, T, D]`):
/// `DepthwiseConv1d(k=7, pad=3) -> LayerNorm(1e-6) -> Linear(D -> inter) -> GELU -> GRN ->
/// Linear(inter -> D) + x`.
#[derive(Debug, Clone)]
pub struct ConvNeXtV2Block<B: PrimBackend> {
    /// Depthwise 1D convolution weights stored as `[7, dim]`.
    pub dw_weight: Parameter<B>,
    /// Depthwise 1D convolution bias `[dim]`.
    pub dw_bias: Parameter<B>,
    /// Channel-last LayerNorm (`eps = 1e-6`).
    pub norm: LayerNorm<B>,
    /// Expansion pointwise projection (`dim -> intermediate_dim`).
    pub pwconv1: Linear<B>,
    /// Global Response Normalization over `intermediate_dim`.
    pub grn: GlobalResponseNorm<B>,
    /// Contraction pointwise projection (`intermediate_dim -> dim`).
    pub pwconv2: Linear<B>,
    dim: usize,
}

impl<B: PrimBackend> ConvNeXtV2Block<B> {
    /// Creates a [`ConvNeXtV2Block`] with `kernel_size = 7, padding = 3`.
    ///
    /// # Errors
    /// Propagates allocation errors.
    pub fn new(dev: &Device<B>, dim: usize, intermediate_dim: usize) -> Result<Self> {
        Ok(Self {
            dw_weight: Parameter::new(init::zeros(dev, [7, dim])?),
            dw_bias: Parameter::new(init::zeros(dev, [dim])?),
            norm: LayerNorm::new(dev, dim, 1e-6)?,
            pwconv1: Linear::new(dev, dim, intermediate_dim, true)?,
            grn: GlobalResponseNorm::new(dev, intermediate_dim)?,
            pwconv2: Linear::new(dev, intermediate_dim, dim, true)?,
            dim,
        })
    }

    /// Returns the channel width `dim`.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Forward pass (`x: [B, T, D] -> [B, T, D]`).
    ///
    /// # Errors
    /// Propagates tensor/autograd execution errors.
    pub fn forward(&self, x: &Variable<B>) -> Result<Variable<B>> {
        let t_len = x.dims()[1];
        let x_pad = x.pad(&[(0, 0), (3, 3), (0, 0)], 0.0)?;
        let dw_w = self.dw_weight.var();
        let mut acc: Option<Variable<B>> = None;
        for j in 0..7 {
            let sl = x_pad.narrow(1, j, t_len)?;
            let wj = dw_w.narrow(0, j, 1)?.reshape([1, 1, self.dim])?;
            let term = sl.mul(&wj)?;
            acc = Some(match acc {
                Some(a) => a.add(&term)?,
                None => term,
            });
        }
        let h = acc
            .unwrap_or_else(|| x.clone())
            .add(&self.dw_bias.var().reshape([1, 1, self.dim])?)?;
        let h = self.norm.forward(&h)?;
        let h = self.pwconv1.forward(&h)?.gelu()?;
        let h = self.grn.forward(&h)?;
        let h = self.pwconv2.forward(&h)?;
        Ok(x.add(&h)?)
    }
}

impl<B: PrimBackend> Module<B> for ConvNeXtV2Block<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        out.insert(join_prefix(prefix, "dw_weight"), self.dw_weight.clone());
        out.insert(join_prefix(prefix, "dw_bias"), self.dw_bias.clone());
        self.norm
            .named_parameters(&join_prefix(prefix, "norm"), out);
        self.pwconv1
            .named_parameters(&join_prefix(prefix, "pwconv1"), out);
        self.grn.named_parameters(&join_prefix(prefix, "grn"), out);
        self.pwconv2
            .named_parameters(&join_prefix(prefix, "pwconv2"), out);
    }
}

/// Diffusion / Flow-Matching sinusoidal timestep embedding + 2-layer SiLU MLP
/// (`t: [B]` -> `sin/cos [B, freq_dim]` -> `Linear -> SiLU -> Linear -> [B, out_dim]`).
#[derive(Debug, Clone)]
pub struct SinusoidalTimeEmbedding<B: PrimBackend> {
    /// First MLP projection (`freq_dim -> out_dim`).
    pub mlp_0: Linear<B>,
    /// Second MLP projection (`out_dim -> out_dim`).
    pub mlp_2: Linear<B>,
    freq_dim: usize,
    scale: f32,
}

impl<B: PrimBackend> SinusoidalTimeEmbedding<B> {
    /// Creates a [`SinusoidalTimeEmbedding`] with `freq_dim` sinusoidal channels (`256` standard)
    /// and frequency multiplier `scale` (`1000.0` for `F5-TTS` / continuous `[0, 1]` flow time).
    ///
    /// # Errors
    /// Propagates allocation errors.
    pub fn new(dev: &Device<B>, freq_dim: usize, out_dim: usize, scale: f32) -> Result<Self> {
        Ok(Self {
            mlp_0: Linear::new(dev, freq_dim, out_dim, true)?,
            mlp_2: Linear::new(dev, out_dim, out_dim, true)?,
            freq_dim,
            scale,
        })
    }

    /// Encodes a batch of scalar timesteps `t_vals` (`[B]`) into `[B, out_dim]` conditioning
    /// vectors.
    ///
    /// # Errors
    /// Propagates tensor/autograd execution errors.
    pub fn forward_scalars(&self, dev: &Device<B>, t_vals: &[f32]) -> Result<Variable<B>> {
        let half = self.freq_dim / 2;
        let step = 10_000.0_f32.ln() / (half.saturating_sub(1).max(1)) as f32;
        let freqs: Vec<f32> = (0..half).map(|i| (-(i as f32) * step).exp()).collect();
        let mut out = Vec::with_capacity(t_vals.len() * self.freq_dim);
        for &t in t_vals {
            let st = self.scale * t;
            for &f in &freqs {
                out.push((st * f).sin());
            }
            for &f in &freqs {
                out.push((st * f).cos());
            }
        }
        let emb = Variable::constant(tensa_tensor::Tensor::from_slice_f32(
            dev,
            &out,
            [t_vals.len(), self.freq_dim],
        )?);
        let h = self.mlp_0.forward(&emb)?.silu()?;
        self.mlp_2.forward(&h)
    }
}

impl<B: PrimBackend> Module<B> for SinusoidalTimeEmbedding<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.mlp_0
            .named_parameters(&join_prefix(prefix, "mlp_0"), out);
        self.mlp_2
            .named_parameters(&join_prefix(prefix, "mlp_2"), out);
    }
}

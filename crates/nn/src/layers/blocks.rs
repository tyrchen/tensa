//! High-level reusable architecture blocks (`TransformerBlock`, `ResNetBlock`, `DiTBlock`,
//! `UNetBlock`) (`clade:DES-504`).
#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use tensa_autograd::{Conv2dConfig, Variable};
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
        let h = x.add(&self.attn.forward(&n1, None, false)?.mul(&gate_msa)?)?;

        let n2 = self
            .norm2
            .forward(&h)?
            .mul(&scale_mlp.add_scalar(1.0)?)?
            .add(&shift_mlp)?;
        let mlp = self.mlp_fc2.forward(&self.mlp_fc1.forward(&n2)?.gelu()?)?;
        Ok(h.add(&mlp.mul(&gate_mlp)?)?)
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

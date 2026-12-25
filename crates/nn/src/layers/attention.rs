//! Multi-Head / Grouped-Query Self- and Cross-Attention (`clade:DES-504`).
#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use tensa_autograd::{Variable, mha_qkv_sdpa, sdpa_bshd};
use tensa_core::DType;
use tensa_tensor::{Device, PrimBackend};

use super::Linear;
use crate::{
    error::{NnError, Result},
    module::{Module, Parameter, join_prefix},
};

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
        if attn_bias.is_none()
            && self.num_heads == self.num_kv_heads
            && x.rank() == 3
            && x.dtype() == DType::F32
        {
            let wq = self.q_proj.weight.var();
            let wk = self.k_proj.weight.var();
            let wv = self.v_proj.weight.var();
            let bq = self.q_proj.bias.as_ref().map(Parameter::var);
            let bk = self.k_proj.bias.as_ref().map(Parameter::var);
            let bv = self.v_proj.bias.as_ref().map(Parameter::var);
            let ctx = mha_qkv_sdpa(
                x,
                &wq,
                bq.as_ref(),
                &wk,
                bk.as_ref(),
                &wv,
                bv.as_ref(),
                self.num_heads,
                is_causal,
            )?;
            return self.o_proj.forward(&ctx);
        }
        let q = self
            .q_proj
            .forward(x)?
            .reshape([b, s, self.num_heads, self.head_dim])?;
        let k = self
            .k_proj
            .forward(x)?
            .reshape([b, s, self.num_kv_heads, self.head_dim])?;
        let v = self
            .v_proj
            .forward(x)?
            .reshape([b, s, self.num_kv_heads, self.head_dim])?;
        let ctx = sdpa_bshd(&q, &k, &v, attn_bias, is_causal, None)?.reshape([
            b,
            s,
            self.num_heads * self.head_dim,
        ])?;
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

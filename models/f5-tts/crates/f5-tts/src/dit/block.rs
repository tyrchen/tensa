//! Grouped positional convolution and fused `F5-TTS` DiT transformer block.

use std::{
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use tensa_audio_train::{AudioTrainError, Result};
use tensa_autograd::{
    Variable, adaln_modulate, gate_residual_add, gelu_mlp_bias, is_grad_enabled, layer_norm, mish,
    rope_interleaved_bshd, sdpa_bshd,
};
use tensa_core::DType;
use tensa_nn::{Linear, LoraConfig, LoraLinear, Parameter, init, join_prefix};
use tensa_tensor::{Device, PrimBackend, Tensor};

#[cfg(doc)]
use super::F5DiT;

/// High-throughput Grouped Conv1d (`groups=16, kernel_size=31, pad=15`) backed by the single-pass
/// fused `Tensor::grouped_conv1d_btc` kernel (with optional fused Mish) when gradients are not
/// needed through this frozen positional layer, falling back to differentiable batched GEMM when
/// full-model gradients are active.
#[derive(Debug, Clone)]
pub(super) struct GroupedConv1d31<B: PrimBackend> {
    /// Channel-last grouped kernel `[dim, 31, g_dim]` matching `Tensor::grouped_conv1d_btc`.
    pub(super) weight_dkg: Parameter<B>,
    /// Optional reversible BF16 weight cache for [`F5DiT::prepare_for_eval`].
    pub(super) bf16_weight_dkg: Option<Tensor<B>>,
    pub(super) bias: Parameter<B>, // [dim]
    pub(super) groups: usize,
    pub(super) g_dim: usize,
}

impl<B: PrimBackend> GroupedConv1d31<B> {
    pub(super) fn new(dev: &Device<B>, dim: usize, groups: usize) -> Result<Self> {
        let g_dim = dim / groups;
        Ok(Self {
            weight_dkg: Parameter::new(init::zeros(dev, [dim, 31, g_dim])?),
            bf16_weight_dkg: None,
            bias: Parameter::new(init::zeros(dev, [dim])?),
            groups,
            g_dim,
        })
    }

    pub(super) fn forward_maybe_mish(
        &self,
        x: &Variable<B>,
        fuse_mish: bool,
    ) -> Result<Variable<B>> {
        let need_bwd = is_grad_enabled()
            && (x.requires_grad()
                || self.weight_dkg.var().requires_grad()
                || self.bias.var().requires_grad());
        if !need_bwd {
            let w_data = self
                .bf16_weight_dkg
                .clone()
                .unwrap_or_else(|| self.weight_dkg.data());
            let y = x.data().grouped_conv1d_btc(
                &w_data,
                &self.bias.data(),
                self.groups,
                15,
                fuse_mish,
            )?;
            return Ok(Variable::constant(y));
        }
        // Differentiable fallback for full-model fine-tuning
        let dims = x.dims();
        let (bsz, t_len, dim) = (dims[0], dims[1], dims[2]);
        let x_pad = x.pad(&[(0, 0), (15, 15), (0, 0)], 0.0)?;
        let xg = x_pad
            .reshape([bsz, t_len + 30, self.groups, self.g_dim])?
            .transpose(1, 2)?
            .contiguous()?;
        let mut windows = Vec::with_capacity(31);
        for j in 0..31 {
            windows.push(xg.narrow(2, j, t_len)?);
        }
        let refs: Vec<&Variable<B>> = windows.iter().collect();
        let im2col = Variable::cat(&refs, -1)?;
        // weight_dkg [G*Dg, 31, Dg] -> [1, G, 31*Dg, Dg]
        let w = self
            .weight_dkg
            .var()
            .reshape([self.groups, self.g_dim, 31 * self.g_dim])?
            .transpose(1, 2)?
            .unsqueeze(0)?;
        let y = im2col
            .matmul(&w)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape([bsz, t_len, dim])?
            .add(&self.bias.var().reshape([1, 1, dim])?)?;
        if fuse_mish { Ok(mish(&y)?) } else { Ok(y) }
    }
}

/// Optional inference cache built when LoRA weights are folded into base projections:
/// always holds the fused 3-in-1 QKV weight/bias (`[3*D, D]` + `[3*D]`), and when preserving
/// lossless FP32 base weights for reversible training-time evaluation, holds separate BF16 copies
/// of `to_out`, `ff0`, and `ff2` so `base.weight` is never rounded to BF16.
#[derive(Debug, Clone)]
pub(super) struct BlockInferenceCache<B: PrimBackend> {
    pub(super) qkv_weight: Tensor<B>, // [3 * dim, dim]
    pub(super) qkv_bias: Tensor<B>,   // [3 * dim]
    pub(super) out_weight: Option<Tensor<B>>,
    pub(super) ff0_weight: Option<Tensor<B>>,
    pub(super) ff2_weight: Option<Tensor<B>>,
}

/// One `F5-TTS` DiT block built entirely on fused `tensa-autograd` super-ops:
/// `layer_norm` + `adaln_modulate` + fused QKV + `rope_interleaved_bshd` + `sdpa_bshd` (NAX
/// FlashAttention-2) + `gate_residual_add` + `gelu_mlp_bias`.
#[derive(Debug, Clone)]
pub(super) struct DiTBlock<B: PrimBackend> {
    pub(super) attn_norm_linear: Linear<B>,
    pub(super) to_q: LoraLinear<B>,
    pub(super) to_k: LoraLinear<B>,
    pub(super) to_v: LoraLinear<B>,
    pub(super) to_out: LoraLinear<B>,
    pub(super) ff0: LoraLinear<B>,
    pub(super) ff2: LoraLinear<B>,
    pub(super) infer_cache: Option<BlockInferenceCache<B>>,
    fp32_base_dropped: Arc<AtomicBool>,
    pub(super) dim: usize,
    pub(super) heads: usize,
    pub(super) head_dim: usize,
}

impl<B: PrimBackend> DiTBlock<B> {
    pub(super) fn new(
        dev: &Device<B>,
        dim: usize,
        heads: usize,
        head_dim: usize,
        ff_mult: usize,
        lora: LoraConfig,
    ) -> Result<Self> {
        let inner = heads * head_dim;
        let ff_dim = dim * ff_mult;
        Ok(Self {
            attn_norm_linear: Linear::new(dev, dim, dim * 6, true)?,
            to_q: LoraLinear::new(dev, dim, inner, true, lora)?,
            to_k: LoraLinear::new(dev, dim, inner, true, lora)?,
            to_v: LoraLinear::new(dev, dim, inner, true, lora)?,
            to_out: LoraLinear::new(dev, inner, dim, true, lora)?,
            ff0: LoraLinear::new(dev, dim, ff_dim, true, lora)?,
            ff2: LoraLinear::new(dev, ff_dim, dim, true, lora)?,
            infer_cache: None,
            fp32_base_dropped: Arc::new(AtomicBool::new(false)),
            dim,
            heads,
            head_dim,
        })
    }

    /// Merges LoRA adapters into base weights and builds the 3-in-1 fused QKV weight matrix for
    /// maximum inference throughput.
    ///
    /// When `use_bf16` is `true`:
    /// - `keep_fp32_base = true` (training-time eval): keeps all `base.weight` tensors lossless in
    ///   `DType::F32` and caches separate BF16 copies in [`BlockInferenceCache`] so
    ///   [`Self::unmerge_inference`] restores exact FP32 base weights without BF16 rounding drift.
    /// - `keep_fp32_base = false` (standalone inference): replaces `to_out`/`ff0`/`ff2` base
    ///   weights in place with BF16 to halve VRAM (`~680 MB`) and marks the block non-unmergeable.
    pub(super) fn prepare_fused_inference(
        &mut self,
        use_bf16: bool,
        keep_fp32_base: bool,
    ) -> Result<()> {
        if self.fp32_base_dropped.load(Ordering::Acquire) {
            return Err(AudioTrainError::InvalidArg(
                "DiTBlock FP32 base weights were already converted in-place to BF16".into(),
            ));
        }
        self.to_q.merge_into_base()?;
        self.to_k.merge_into_base()?;
        self.to_v.merge_into_base()?;
        self.to_out.merge_into_base()?;
        self.ff0.merge_into_base()?;
        self.ff2.merge_into_base()?;

        let wq = self.to_q.base.weight.data();
        let wk = self.to_k.base.weight.data();
        let wv = self.to_v.base.weight.data();
        let weight_f32 = Tensor::cat(&[&wq, &wk, &wv], 0)?;
        let qkv_weight = if use_bf16 {
            weight_f32.to_dtype(DType::BF16)?
        } else {
            weight_f32
        };
        let (out_weight, ff0_weight, ff2_weight) = if use_bf16 && keep_fp32_base {
            (
                Some(self.to_out.base.weight.data().to_dtype(DType::BF16)?),
                Some(self.ff0.base.weight.data().to_dtype(DType::BF16)?),
                Some(self.ff2.base.weight.data().to_dtype(DType::BF16)?),
            )
        } else {
            if use_bf16 {
                self.to_out
                    .base
                    .weight
                    .set_data(self.to_out.base.weight.data().to_dtype(DType::BF16)?);
                self.ff0
                    .base
                    .weight
                    .set_data(self.ff0.base.weight.data().to_dtype(DType::BF16)?);
                self.ff2
                    .base
                    .weight
                    .set_data(self.ff2.base.weight.data().to_dtype(DType::BF16)?);
                self.fp32_base_dropped.store(true, Ordering::Release);
            }
            (None, None, None)
        };
        if let (Some(bq), Some(bk), Some(bv)) = (
            self.to_q.base.bias.as_ref(),
            self.to_k.base.bias.as_ref(),
            self.to_v.base.bias.as_ref(),
        ) {
            let qkv_bias = Tensor::cat(&[&bq.data(), &bk.data(), &bv.data()], 0)?;
            self.infer_cache = Some(BlockInferenceCache {
                qkv_weight,
                qkv_bias,
                out_weight,
                ff0_weight,
                ff2_weight,
            });
        }
        Ok(())
    }

    /// Reverses [`Self::prepare_fused_inference`] so LoRA training or adapter swapping can resume
    /// with exact FP32 base weights.
    pub(super) fn unmerge_inference(&mut self) -> Result<()> {
        if self.fp32_base_dropped.load(Ordering::Acquire) {
            return Err(AudioTrainError::InvalidArg(
                "cannot unmerge after in-place BF16 inference conversion; call \
                 prepare_for_eval(true) during training to preserve FP32 base weights"
                    .into(),
            ));
        }
        self.infer_cache = None;
        for lin in [
            &mut self.to_q,
            &mut self.to_k,
            &mut self.to_v,
            &mut self.to_out,
            &mut self.ff0,
            &mut self.ff2,
        ] {
            lin.unmerge_from_base()?;
        }
        Ok(())
    }

    pub(super) fn forward(
        &self,
        x: &Variable<B>,
        t_silu: &Variable<B>,
        rope_cos: &Tensor<B>,
        rope_sin: &Tensor<B>,
        mask_3d: Option<&Variable<B>>,
        attn_bias: Option<&Variable<B>>,
    ) -> Result<Variable<B>> {
        let mod_all = self.attn_norm_linear.forward(t_silu)?; // [B, 6*D]
        self.forward_with_mod(x, &mod_all, None, rope_cos, rope_sin, mask_3d, attn_bias)
    }

    pub(super) fn forward_with_mod(
        &self,
        x: &Variable<B>,
        mod_all: &Variable<B>,
        pre_norm_attn: Option<&Variable<B>>,
        rope_cos: &Tensor<B>,
        rope_sin: &Tensor<B>,
        mask_3d: Option<&Variable<B>>,
        attn_bias: Option<&Variable<B>>,
    ) -> Result<Variable<B>> {
        let dims = x.dims();
        let (bsz, seq_len) = (dims[0], dims[1]);
        let d = self.dim;

        // 1. Fused adaLN-Zero modulation (reuses precomputed `mod_all` & optional block-0 norm)
        let norm = if let Some(pre) = pre_norm_attn {
            pre.clone()
        } else {
            let norm_x = layer_norm(x, None, None, 1e-6)?;
            adaln_modulate(&norm_x, mod_all, 0, d)?
        };

        // 2. QKV projections -> [B, S, H, Dh] zero-transpose layout
        let (q4, k4, v4) = if let Some(ref cache) = self.infer_cache {
            let m = bsz * seq_len;
            let norm2d = norm.data().contiguous()?.reshape([m, d])?;
            let qkv_out = norm2d
                .linear_nt_bias(&cache.qkv_weight, &cache.qkv_bias)?
                .reshape([bsz, seq_len, 3 * d])?;
            let qv = Variable::constant(qkv_out);
            let q = qv
                .narrow(-1, 0, d)?
                .reshape([bsz, seq_len, self.heads, self.head_dim])?;
            let k = qv
                .narrow(-1, d, d)?
                .reshape([bsz, seq_len, self.heads, self.head_dim])?;
            let v = qv
                .narrow(-1, 2 * d, d)?
                .reshape([bsz, seq_len, self.heads, self.head_dim])?;
            (q, k, v)
        } else {
            let q = self
                .to_q
                .forward(&norm)?
                .reshape([bsz, seq_len, self.heads, self.head_dim])?;
            let k = self
                .to_k
                .forward(&norm)?
                .reshape([bsz, seq_len, self.heads, self.head_dim])?;
            let v = self
                .to_v
                .forward(&norm)?
                .reshape([bsz, seq_len, self.heads, self.head_dim])?;
            (q, k, v)
        };

        // 3. Single-kernel fused Interleaved RoPE on [B, S, H, Dh] + NAX FlashAttention-2 Uses
        //    Metal 4 NAX BF16 FlashAttention-2 directly during BF16 inference when unmasked.
        let q = rope_interleaved_bshd(&q4, rope_cos, rope_sin)?;
        let k = rope_interleaved_bshd(&k4, rope_cos, rope_sin)?;
        let use_bf16_sdpa = !is_grad_enabled()
            && attn_bias.is_none()
            && self
                .infer_cache
                .as_ref()
                .is_some_and(|c| c.qkv_weight.dtype() == DType::BF16)
            && q.data()
                .device()
                .prim_ops()
                .has_sdpa_bshd_nax_bf16(self.head_dim);
        let y4 = if use_bf16_sdpa {
            let scale = 1.0_f32 / (self.head_dim as f32).sqrt();
            let q_bf16 = q.data().to_dtype(DType::BF16)?;
            let k_bf16 = k.data().to_dtype(DType::BF16)?;
            let v_bf16 = v4.data().to_dtype(DType::BF16)?;
            let (o, _) = Tensor::sdpa_bshd_nax_fwd(&q_bf16, &k_bf16, &v_bf16, false, scale)?;
            Variable::constant(o)
        } else {
            sdpa_bshd(&q, &k, &v4, attn_bias, false, None)?
        };
        let y = y4.reshape([bsz, seq_len, d])?;

        let mut attn_out = if let Some(ref cache) = self.infer_cache
            && let Some(b_out) = self.to_out.base.bias.as_ref()
        {
            let y2d = y.data().contiguous()?.reshape([bsz * seq_len, d])?;
            let w_out = cache
                .out_weight
                .as_ref()
                .cloned()
                .unwrap_or_else(|| self.to_out.base.weight.data());
            Variable::constant(
                y2d.linear_nt_bias(&w_out, &b_out.data())?
                    .reshape([bsz, seq_len, d])?,
            )
        } else {
            self.to_out.forward(&y)?
        };
        if let Some(m3) = mask_3d {
            attn_out = attn_out.mul(m3)?;
        }

        // 4. Fused gated residual add + Fused LayerNorm + adaLN + Fused GELU-MLP
        let x = gate_residual_add(x, &attn_out, mod_all, 2 * d)?;
        let norm_ff_base = layer_norm(&x, None, None, 1e-6)?;
        let norm_ff = adaln_modulate(&norm_ff_base, mod_all, 3 * d, 4 * d)?;

        let use_fused_mlp = (!self.ff0.has_lora() || self.ff0.is_merged())
            && (!self.ff2.has_lora() || self.ff2.is_merged())
            && norm_ff.dtype() == DType::F32;
        let ff_out = if use_fused_mlp
            && let (Some(b1), Some(b2)) = (self.ff0.base.bias.as_ref(), self.ff2.base.bias.as_ref())
        {
            let w1 = self
                .infer_cache
                .as_ref()
                .and_then(|c| c.ff0_weight.as_ref())
                .map(|w| Variable::constant(w.clone()))
                .unwrap_or_else(|| self.ff0.base.weight.var());
            let w2 = self
                .infer_cache
                .as_ref()
                .and_then(|c| c.ff2_weight.as_ref())
                .map(|w| Variable::constant(w.clone()))
                .unwrap_or_else(|| self.ff2.base.weight.var());
            gelu_mlp_bias(&norm_ff, &w1, &b1.var(), &w2, &b2.var())?
        } else {
            self.ff2.forward(&self.ff0.forward(&norm_ff)?.gelu()?)?
        };
        Ok(gate_residual_add(&x, &ff_out, mod_all, 5 * d)?)
    }

    pub(super) fn lora_named_parameters(
        &self,
        prefix: &str,
        out: &mut BTreeMap<String, Parameter<B>>,
    ) {
        self.to_q
            .lora_named_parameters(&join_prefix(prefix, "attn.to_q"), out);
        self.to_k
            .lora_named_parameters(&join_prefix(prefix, "attn.to_k"), out);
        self.to_v
            .lora_named_parameters(&join_prefix(prefix, "attn.to_v"), out);
        self.to_out
            .lora_named_parameters(&join_prefix(prefix, "attn.to_out"), out);
        self.ff0
            .lora_named_parameters(&join_prefix(prefix, "ff.0"), out);
        self.ff2
            .lora_named_parameters(&join_prefix(prefix, "ff.2"), out);
    }
}

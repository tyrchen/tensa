//! High-performance pure-Rust GPU `F5-TTS` v1 Diffusion Transformer (`DiT`) on `tensa`.
//!
//! Composes core `tensa-nn` primitives ([`LoraLinear`], [`ConvNeXtV2Block`],
//! [`SinusoidalTimeEmbedding`]) with core `tensa-autograd` fused super-ops:
//! - [`tensa_autograd::layer_norm`] (single-pass SIMD GPU LayerNorm)
//! - [`tensa_autograd::adaln_modulate`] & [`tensa_autograd::gate_residual_add`] (fused adaLN-Zero)
//! - [`tensa_autograd::rope_interleaved_bshd`] (zero-transpose single-kernel Interleaved RoPE)
//! - [`tensa_autograd::sdpa_bshd`] (Metal 4 NAX FlashAttention-2 / CUDA FlashAttention, O(S) VRAM)
//! - [`tensa_autograd::gelu_mlp_bias`] (fused NAX GEMM + Bias + GELU super-op when LoRA is merged)
//! - 3-in-1 fused QKV projection + 1-GEMM `ConvPositionEmbedding` + precomputed ODE RoPE/timestep
//!   tables + official `SWivid/F5-TTS` Sway & EPSS (Empirically Pruned Step Sampling) schedules.
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods, clippy::too_many_arguments)]

use std::{
    collections::BTreeMap,
    f32::consts::PI,
    fs,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

use rand::{Rng, SeedableRng, rngs::StdRng};
use safetensors::SafeTensors;
use serde::{Deserialize, Serialize};
use tensa_audio_train::{AudioTrainError, Result, VOCOS_NMELS, Vocos24k, read_f32_tensor};
use tensa_autograd::{
    Variable, adaln_modulate, gate_residual_add, gelu_mlp_bias, is_grad_enabled, layer_norm, mish,
    no_grad, rope_interleaved_bshd, sdpa_bshd,
};
use tensa_core::DType;
use tensa_nn::{
    ConvNeXtV2Block, Embedding, Linear, LoraConfig, LoraLinear, Module, Parameter,
    SinusoidalTimeEmbedding, init, join_prefix,
};
use tensa_tensor::{Device, PrimBackend, Tensor};

/// Log-Mel lower floor used by `SWivid/F5-TTS` (`ln(1e-5)`).
pub const MEL_LOG_FLOOR: f32 = -11.512_925;

/// Extracts exact `F5-TTS` 100-bin Log-Mel (`log(clamp(mel, min=1e-5))`) using `Vocos24k`.
///
/// # Errors
/// Propagates `Vocos24k::extract_mel` or clamp errors.
pub fn vocos_mel_f5<B: PrimBackend>(vocos: &Vocos24k<B>, wav: &Tensor<B>) -> Result<Tensor<B>> {
    let raw = vocos.extract_mel(wav)?;
    Ok(raw.clamp(MEL_LOG_FLOOR, f32::MAX)?)
}

/// Architecture configuration for [`F5DiT`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct F5Config {
    /// DiT hidden dimension (`1024` for `F5TTS_v1_Base`, `768` for `F5TTS_Small`).
    pub dim: usize,
    /// Number of DiT transformer blocks (`22` for `F5TTS_v1_Base`).
    pub depth: usize,
    /// Attention head count (`16` for `F5TTS_v1_Base`).
    pub heads: usize,
    /// Per-head dimension (`64`).
    pub dim_head: usize,
    /// FFN expansion multiplier (`2` for `F5TTS_v1_Base`).
    pub ff_mult: usize,
    /// Mel channel count (`100` for `Vocos24k`).
    pub mel_dim: usize,
    /// Vocabulary size excluding filler token 0 (`2545` for `F5TTS_v1_Base`).
    pub text_num_embeds: usize,
    /// Text embedding hidden dimension (`512`).
    pub text_dim: usize,
    /// Number of `ConvNeXtV2` text refinement blocks (`4`).
    pub conv_layers: usize,
}

impl Default for F5Config {
    fn default() -> Self {
        Self {
            dim: 1024,
            depth: 22,
            heads: 16,
            dim_head: 64,
            ff_mult: 2,
            mel_dim: VOCOS_NMELS,
            text_num_embeds: 2545,
            text_dim: 512,
            conv_layers: 4,
        }
    }
}

/// Reusable pre-encoded reference prompt for fast warm serving / batch inference.
#[derive(Debug, Clone)]
pub struct PreparedRef<B: PrimBackend> {
    /// Extracted 100-bin Log-Mel `[1, ref_frames, 100]` on device.
    pub ref_mel: Tensor<B>,
    /// Cleaned reference transcript with trailing boundary punctuation.
    pub ref_text: String,
    /// Number of reference audio frames.
    pub ref_frames: usize,
}

/// Optional per-stage wall-clock latency breakdown returned by [`F5DiT::sample_mel_profiled`].
#[derive(Debug, Clone, Copy, Default)]
pub struct SampleProfile {
    /// Text conditioning (`ConvNeXtV2` × 4) + RoPE/timestep precomputation time in ms.
    pub prep_ms: f32,
    /// Total ODE Euler sampling time across all NFE steps in ms.
    pub ode_ms: f32,
    /// Number of NFE steps executed.
    pub steps: usize,
    /// Total sequence length (`ref_frames + gen_frames`).
    pub total_frames: usize,
    /// Number of ODE steps where TeaCache reused the 22-block DiT residual.
    pub tea_skipped: usize,
    /// Number of tail ODE steps that ran `B=1` conditional-only (Tail CFG-Skip).
    pub cfg_skipped: usize,
}

/// Optional inference-time ODE acceleration knobs for [`F5DiT::sample_mel_with_options`].
#[derive(Debug, Clone, Copy)]
pub struct SampleOptions {
    /// Use `SWivid/F5-TTS` Empirically Pruned Step Sampling (EPSS) schedule.
    pub use_epss: bool,
    /// Number of final ODE steps to execute conditional-only (`B=1`, skipping the null CFG pass)
    /// when `cfg_strength > 0`. Always preserves CFG on step 0. `0` disables.
    pub cfg_skip_tail: usize,
    /// TeaCache accumulated relative-L1 threshold on block-0 modulated hidden states (`0.0`
    /// disables; typical fast range `0.08..=0.16`). Never skips the first or last ODE step.
    pub tea_cache_thresh: f32,
}

impl Default for SampleOptions {
    fn default() -> Self {
        Self {
            use_epss: true,
            cfg_skip_tail: 0,
            tea_cache_thresh: 0.0,
        }
    }
}

/// Official `SWivid/F5-TTS` Empirically Pruned Step Sampling (EPSS) schedule (`use_epss=True`),
/// followed by Sway time warping (`tau = u + sway_coef * (cos(pi/2 * u) - 1 + u)`).
#[must_use]
pub fn epss_timesteps(n_steps: usize, use_epss: bool, sway_coef: f32) -> Vec<f32> {
    let base: Vec<f32> = if use_epss {
        let predefined: Option<&[u32]> = match n_steps {
            5 => Some(&[0, 2, 4, 8, 16, 32]),
            6 => Some(&[0, 2, 4, 6, 8, 16, 32]),
            7 => Some(&[0, 2, 4, 6, 8, 16, 24, 32]),
            10 => Some(&[0, 2, 4, 6, 8, 12, 16, 20, 24, 28, 32]),
            12 => Some(&[0, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32]),
            16 => Some(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32]),
            _ => None,
        };
        if let Some(pts) = predefined {
            pts.iter().map(|&v| v as f32 / 32.0).collect()
        } else {
            (0..=n_steps.max(4))
                .map(|i| i as f32 / n_steps.max(4) as f32)
                .collect()
        }
    } else {
        let s = n_steps.max(4);
        (0..=s).map(|i| i as f32 / s as f32).collect()
    };
    base.into_iter()
        .map(|u| (u + sway_coef * ((0.5 * PI * u).cos() - 1.0 + u)).clamp(0.0, 1.0))
        .collect()
}

/// High-throughput Grouped Conv1d (`groups=16, kernel_size=31, pad=15`) backed by the single-pass
/// fused `Tensor::grouped_conv1d_btc` kernel (with optional fused Mish) when gradients are not
/// needed through this frozen positional layer, falling back to differentiable batched GEMM when
/// full-model gradients are active.
#[derive(Debug, Clone)]
struct GroupedConv1d31<B: PrimBackend> {
    /// Channel-last grouped kernel `[dim, 31, g_dim]` matching `Tensor::grouped_conv1d_btc`.
    weight_dkg: Parameter<B>,
    /// Optional reversible BF16 weight cache for [`F5DiT::prepare_for_eval`].
    bf16_weight_dkg: Option<Tensor<B>>,
    bias: Parameter<B>, // [dim]
    groups: usize,
    g_dim: usize,
}

impl<B: PrimBackend> GroupedConv1d31<B> {
    fn new(dev: &Device<B>, dim: usize, groups: usize) -> Result<Self> {
        let g_dim = dim / groups;
        Ok(Self {
            weight_dkg: Parameter::new(init::zeros(dev, [dim, 31, g_dim])?),
            bf16_weight_dkg: None,
            bias: Parameter::new(init::zeros(dev, [dim])?),
            groups,
            g_dim,
        })
    }

    fn forward_maybe_mish(&self, x: &Variable<B>, fuse_mish: bool) -> Result<Variable<B>> {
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
struct BlockInferenceCache<B: PrimBackend> {
    qkv_weight: Tensor<B>, // [3 * dim, dim]
    qkv_bias: Tensor<B>,   // [3 * dim]
    out_weight: Option<Tensor<B>>,
    ff0_weight: Option<Tensor<B>>,
    ff2_weight: Option<Tensor<B>>,
}

/// One `F5-TTS` DiT block built entirely on fused `tensa-autograd` super-ops:
/// `layer_norm` + `adaln_modulate` + fused QKV + `rope_interleaved_bshd` + `sdpa_bshd` (NAX
/// FlashAttention-2) + `gate_residual_add` + `gelu_mlp_bias`.
#[derive(Debug, Clone)]
struct DiTBlock<B: PrimBackend> {
    attn_norm_linear: Linear<B>,
    to_q: LoraLinear<B>,
    to_k: LoraLinear<B>,
    to_v: LoraLinear<B>,
    to_out: LoraLinear<B>,
    ff0: LoraLinear<B>,
    ff2: LoraLinear<B>,
    infer_cache: Option<BlockInferenceCache<B>>,
    fp32_base_dropped: Arc<AtomicBool>,
    dim: usize,
    heads: usize,
    head_dim: usize,
}

impl<B: PrimBackend> DiTBlock<B> {
    fn new(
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
    fn prepare_fused_inference(&mut self, use_bf16: bool, keep_fp32_base: bool) -> Result<()> {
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
    fn unmerge_inference(&mut self) -> Result<()> {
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

    fn forward(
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

    fn forward_with_mod(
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

    fn lora_named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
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

/// Complete pure-Rust GPU `F5-TTS` v1 Diffusion Transformer (`~335M` base params + optional LoRA).
#[derive(Debug, Clone)]
pub struct F5DiT<B: PrimBackend> {
    /// Model architecture config.
    pub cfg: F5Config,
    /// LoRA adapter config.
    pub lora_cfg: LoraConfig,
    time_embed: SinusoidalTimeEmbedding<B>,
    text_embed: Embedding<B>,
    text_blocks: Vec<ConvNeXtV2Block<B>>,
    input_proj: Linear<B>,
    conv_pos_0: GroupedConv1d31<B>,
    conv_pos_2: GroupedConv1d31<B>,
    blocks: Vec<DiTBlock<B>>,
    norm_out_linear: Linear<B>,
    proj_out: Linear<B>,
    inv_freq: Vec<f32>,
}

fn precompute_text_freqs_cis(dim: usize, seq_len: usize) -> Vec<f32> {
    let half = dim / 2;
    let inv_freq: Vec<f32> = (0..half)
        .map(|k| 1.0_f32 / 10_000.0_f32.powf((2 * k) as f32 / dim as f32))
        .collect();
    let mut out = Vec::with_capacity(seq_len * dim);
    for t in 0..seq_len {
        for &inv in &inv_freq {
            out.push(((t as f32) * inv).cos());
        }
        for &inv in &inv_freq {
            out.push(((t as f32) * inv).sin());
        }
    }
    out
}

fn sample_randn_vec(len: usize, rng: &mut StdRng) -> Vec<f32> {
    let mut out = Vec::with_capacity(len);
    let mut i = 0;
    while i < len {
        let u1: f32 = rng.random_range(1e-7_f32..1.0_f32);
        let u2: f32 = rng.random_range(0.0_f32..1.0_f32);
        let r = (-2.0 * u1.ln()).sqrt();
        let th = 2.0 * PI * u2;
        out.push(r * th.cos());
        if i + 1 < len {
            out.push(r * th.sin());
        }
        i += 2;
    }
    out
}

impl<B: PrimBackend> F5DiT<B> {
    /// Allocates an uninitialized [`F5DiT`] on `dev`.
    ///
    /// # Errors
    /// Propagates device allocation errors.
    pub fn new(dev: &Device<B>, cfg: F5Config, lora_cfg: LoraConfig) -> Result<Self> {
        let mut text_blocks = Vec::with_capacity(cfg.conv_layers);
        for _ in 0..cfg.conv_layers {
            text_blocks.push(ConvNeXtV2Block::new(dev, cfg.text_dim, cfg.text_dim * 2)?);
        }
        let mut blocks = Vec::with_capacity(cfg.depth);
        for _ in 0..cfg.depth {
            blocks.push(DiTBlock::new(
                dev,
                cfg.dim,
                cfg.heads,
                cfg.dim_head,
                cfg.ff_mult,
                lora_cfg,
            )?);
        }
        let half = cfg.dim_head / 2;
        let inv_freq: Vec<f32> = (0..half)
            .map(|k| 1.0_f32 / 10_000.0_f32.powf((2 * k) as f32 / cfg.dim_head as f32))
            .collect();
        Ok(Self {
            time_embed: SinusoidalTimeEmbedding::new(dev, 256, cfg.dim, 1000.0)?,
            text_embed: Embedding::new(dev, cfg.text_num_embeds + 1, cfg.text_dim)?,
            text_blocks,
            input_proj: Linear::new(dev, cfg.mel_dim * 2 + cfg.text_dim, cfg.dim, true)?,
            conv_pos_0: GroupedConv1d31::new(dev, cfg.dim, 16)?,
            conv_pos_2: GroupedConv1d31::new(dev, cfg.dim, 16)?,
            blocks,
            norm_out_linear: Linear::new(dev, cfg.dim, cfg.dim * 2, true)?,
            proj_out: Linear::new(dev, cfg.dim, cfg.mel_dim, true)?,
            inv_freq,
            cfg,
            lora_cfg,
        })
    }

    /// Loads pretrained `SWivid/F5-TTS` (`F5TTS_v1_Base/model_1250000.safetensors`) weights onto
    /// `dev`.
    ///
    /// # Errors
    /// Propagates file I/O, safetensors, or shape-mismatch errors.
    pub fn load_hf(
        dev: &Device<B>,
        path: &Path,
        cfg: F5Config,
        lora_cfg: LoraConfig,
    ) -> Result<Self> {
        let raw = fs::read(path)?;
        let st = SafeTensors::deserialize(&raw)?;
        let mut model = Self::new(dev, cfg, lora_cfg)?;
        let pfx = if st
            .names()
            .contains(&"ema_model.transformer.proj_out.weight")
        {
            "ema_model.transformer."
        } else {
            "transformer."
        };

        let load_t_checked = |key: &str, expected: &[usize]| -> Result<Tensor<B>> {
            let full = format!("{pfx}{key}");
            let (sh, vals) = read_f32_tensor(&st, &full)?;
            let expected_len: usize = expected.iter().product();
            if sh != expected || vals.len() != expected_len {
                return Err(AudioTrainError::InvalidArg(format!(
                    "checkpoint tensor {full} shape mismatch: expected {expected:?}, got {sh:?}"
                )));
            }
            Ok(Tensor::from_slice_f32(dev, &vals, sh)?)
        };
        let load_lin = |lin: &Linear<B>, key: &str| -> Result<()> {
            let w_shape = lin.weight.data().dims().to_vec();
            lin.weight
                .set_data(load_t_checked(&format!("{key}.weight"), &w_shape)?);
            if let Some(ref b) = lin.bias {
                let b_shape = b.data().dims().to_vec();
                b.set_data(load_t_checked(&format!("{key}.bias"), &b_shape)?);
            }
            Ok(())
        };

        load_lin(&model.time_embed.mlp_0, "time_embed.time_mlp.0")?;
        load_lin(&model.time_embed.mlp_2, "time_embed.time_mlp.2")?;
        let text_embed_shape = model.text_embed.weight.data().dims().to_vec();
        model.text_embed.weight.set_data(load_t_checked(
            "text_embed.text_embed.weight",
            &text_embed_shape,
        )?);

        for (i, blk) in model.text_blocks.iter().enumerate() {
            let p = format!("text_embed.text_blocks.{i}");
            let dw_key = format!("{pfx}{p}.dwconv.weight");
            let (dw_sh, dw) = read_f32_tensor(&st, &dw_key)?;
            let dim = blk.dim();
            let expected_dw = [dim, 1, 7];
            if dw_sh != expected_dw || dw.len() != dim * 7 {
                return Err(AudioTrainError::InvalidArg(format!(
                    "checkpoint tensor {dw_key} shape mismatch: expected {expected_dw:?}, got \
                     {dw_sh:?}"
                )));
            }
            let mut dw_t = vec![0.0_f32; 7 * dim];
            for c in 0..dim {
                for j in 0..7 {
                    dw_t[j * dim + c] = dw[c * 7 + j];
                }
            }
            blk.dw_weight
                .set_data(Tensor::from_slice_f32(dev, &dw_t, [7, dim])?);
            blk.dw_bias
                .set_data(load_t_checked(&format!("{p}.dwconv.bias"), &[dim])?);
            blk.norm
                .weight
                .set_data(load_t_checked(&format!("{p}.norm.weight"), &[dim])?);
            blk.norm
                .bias
                .set_data(load_t_checked(&format!("{p}.norm.bias"), &[dim])?);
            load_lin(&blk.pwconv1, &format!("{p}.pwconv1"))?;
            let grn_shape = blk.grn.gamma.data().dims().to_vec();
            blk.grn
                .gamma
                .set_data(load_t_checked(&format!("{p}.grn.gamma"), &grn_shape)?);
            blk.grn
                .beta
                .set_data(load_t_checked(&format!("{p}.grn.beta"), &grn_shape)?);
            load_lin(&blk.pwconv2, &format!("{p}.pwconv2"))?;
        }

        load_lin(&model.input_proj, "input_embed.proj")?;
        let load_gconv = |gc: &GroupedConv1d31<B>, key: &str| -> Result<()> {
            // HF weight: [C_out=1024, C_in_g=64, K=31] -> [C_out=1024, K=31, C_in_g=64]
            let w_key = format!("{pfx}{key}.weight");
            let (w_sh, w) = read_f32_tensor(&st, &w_key)?;
            let dim = gc.groups * gc.g_dim;
            let dg = gc.g_dim;
            let expected_w = [dim, dg, 31];
            if w_sh != expected_w || w.len() != dim * dg * 31 {
                return Err(AudioTrainError::InvalidArg(format!(
                    "checkpoint tensor {w_key} shape mismatch: expected {expected_w:?}, got \
                     {w_sh:?}"
                )));
            }
            let mut w_dkg = vec![0.0_f32; dim * 31 * dg];
            for out_c in 0..dim {
                for ci in 0..dg {
                    for k in 0..31 {
                        let src = (out_c * dg + ci) * 31 + k;
                        let dst = (out_c * 31 + k) * dg + ci;
                        w_dkg[dst] = w[src];
                    }
                }
            }
            gc.weight_dkg
                .set_data(Tensor::from_slice_f32(dev, &w_dkg, [dim, 31, dg])?);
            gc.bias
                .set_data(load_t_checked(&format!("{key}.bias"), &[dim])?);
            Ok(())
        };
        load_gconv(&model.conv_pos_0, "input_embed.conv_pos_embed.conv1d.0")?;
        load_gconv(&model.conv_pos_2, "input_embed.conv_pos_embed.conv1d.2")?;

        if let Ok((inv_sh, inv)) = read_f32_tensor(&st, &format!("{pfx}rotary_embed.inv_freq")) {
            let expected_half = model.cfg.dim_head / 2;
            if inv_sh != [expected_half] || inv.len() != expected_half {
                return Err(AudioTrainError::InvalidArg(format!(
                    "checkpoint rotary_embed.inv_freq shape mismatch: expected [{expected_half}], \
                     got {inv_sh:?}"
                )));
            }
            model.inv_freq = inv;
        }

        for (i, blk) in model.blocks.iter().enumerate() {
            let p = format!("transformer_blocks.{i}");
            load_lin(&blk.attn_norm_linear, &format!("{p}.attn_norm.linear"))?;
            load_lin(&blk.to_q.base, &format!("{p}.attn.to_q"))?;
            load_lin(&blk.to_k.base, &format!("{p}.attn.to_k"))?;
            load_lin(&blk.to_v.base, &format!("{p}.attn.to_v"))?;
            load_lin(&blk.to_out.base, &format!("{p}.attn.to_out.0"))?;
            load_lin(&blk.ff0.base, &format!("{p}.ff.ff.0.0"))?;
            load_lin(&blk.ff2.base, &format!("{p}.ff.ff.2"))?;
        }

        load_lin(&model.norm_out_linear, "norm_out.linear")?;
        load_lin(&model.proj_out, "proj_out")?;
        Ok(model)
    }

    /// Folds LoRA weights into base matrices and caches fused 3-in-1 QKV matrices across all 22
    /// DiT blocks for peak standalone inference throughput (zero LoRA overhead + fused
    /// `gelu_mlp_bias`). Pass `use_bf16 = true` to convert frozen linear weights in-place to
    /// `DType::BF16` (halving VRAM and enabling Metal 4 NAX BF16 Tensor Core GEMMs with FP32
    /// accumulation). Because in-place BF16 conversion drops FP32 base precision, use
    /// [`Self::prepare_for_eval`] when training will resume via [`Self::unmerge_for_training`].
    ///
    /// # Errors
    /// Propagates GPU tensor errors.
    pub fn prepare_for_inference(&mut self, use_bf16: bool) -> Result<()> {
        for blk in &mut self.blocks {
            blk.prepare_fused_inference(use_bf16, false)?;
            if use_bf16 {
                blk.attn_norm_linear
                    .weight
                    .set_data(blk.attn_norm_linear.weight.data().to_dtype(DType::BF16)?);
            }
        }
        if use_bf16 {
            self.conv_pos_0
                .weight_dkg
                .set_data(self.conv_pos_0.weight_dkg.data().to_dtype(DType::BF16)?);
            self.conv_pos_0.bf16_weight_dkg = None;
            self.conv_pos_2
                .weight_dkg
                .set_data(self.conv_pos_2.weight_dkg.data().to_dtype(DType::BF16)?);
            self.conv_pos_2.bf16_weight_dkg = None;
            self.input_proj
                .weight
                .set_data(self.input_proj.weight.data().to_dtype(DType::BF16)?);
            self.norm_out_linear
                .weight
                .set_data(self.norm_out_linear.weight.data().to_dtype(DType::BF16)?);
            self.proj_out
                .weight
                .set_data(self.proj_out.weight.data().to_dtype(DType::BF16)?);
        }
        Ok(())
    }

    /// Reversible inference preparation for periodic evaluation during LoRA training.
    /// When `use_bf16 = true`, caches BF16 inference copies alongside lossless FP32 base weights
    /// so [`Self::unmerge_for_training`] restores bit-exact FP32 base weights.
    ///
    /// # Errors
    /// Propagates GPU tensor errors.
    pub fn prepare_for_eval(&mut self, use_bf16: bool) -> Result<()> {
        for blk in &mut self.blocks {
            blk.prepare_fused_inference(use_bf16, true)?;
        }
        if use_bf16 {
            self.conv_pos_0.bf16_weight_dkg =
                Some(self.conv_pos_0.weight_dkg.data().to_dtype(DType::BF16)?);
            self.conv_pos_2.bf16_weight_dkg =
                Some(self.conv_pos_2.weight_dkg.data().to_dtype(DType::BF16)?);
        }
        Ok(())
    }

    /// Reverses [`Self::prepare_for_eval`] (or FP32 [`Self::prepare_for_inference`]), restoring
    /// separate LoRA branches and exact FP32 base weights for continued fine-tuning.
    ///
    /// # Errors
    /// Returns an error if called after destructive BF16 [`Self::prepare_for_inference`], or
    /// propagates GPU tensor errors.
    pub fn unmerge_for_training(&mut self) -> Result<()> {
        self.conv_pos_0.bf16_weight_dkg = None;
        self.conv_pos_2.bf16_weight_dkg = None;
        for blk in &mut self.blocks {
            blk.unmerge_inference()?;
        }
        Ok(())
    }

    /// Freezes all base pretrained weights and enables gradients exclusively on LoRA adapters.
    pub fn freeze_base_for_lora(&self) -> Vec<Parameter<B>> {
        let mut all = BTreeMap::new();
        self.named_parameters("", &mut all);
        for p in all.values() {
            p.set_requires_grad(false);
        }
        let lora = self.lora_named_parameters();
        let mut trainable = Vec::with_capacity(lora.len());
        for p in lora.into_values() {
            p.set_requires_grad(true);
            trainable.push(p);
        }
        trainable
    }

    /// Returns all LoRA adapter parameters keyed by stable names.
    #[must_use]
    pub fn lora_named_parameters(&self) -> BTreeMap<String, Parameter<B>> {
        let mut out = BTreeMap::new();
        for (i, blk) in self.blocks.iter().enumerate() {
            blk.lora_named_parameters(&format!("blocks.{i}"), &mut out);
        }
        out
    }

    /// Saves only the LoRA adapter parameters to a compact safetensors file (~19 MB for `r=16`).
    ///
    /// # Errors
    /// Propagates safetensors serialization errors.
    pub fn save_lora(&self, path: &Path) -> Result<()> {
        let lora = self.lora_named_parameters();
        let mut host: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::with_capacity(lora.len());
        for (k, p) in lora {
            let t = p.data();
            let dims = t.dims().to_vec();
            let vals = t.to_vec_f32()?;
            let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            host.push((k, dims, bytes));
        }
        let views: Vec<(&str, safetensors::tensor::TensorView<'_>)> = host
            .iter()
            .map(|(k, dims, bytes)| {
                safetensors::tensor::TensorView::new(safetensors::Dtype::F32, dims.clone(), bytes)
                    .map(|tv| (k.as_str(), tv))
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let data = safetensors::serialize(views, None)?;
        fs::write(path, data)?;
        Ok(())
    }

    /// Loads LoRA adapter parameters saved by [`F5DiT::save_lora`].
    ///
    /// # Errors
    /// Propagates file I/O or missing-key errors.
    pub fn load_lora(&self, dev: &Device<B>, path: &Path) -> Result<()> {
        let raw = fs::read(path)?;
        self.load_lora_bytes(dev, &raw)
    }

    /// Loads LoRA adapter parameters directly from an in-memory safetensors byte slice.
    ///
    /// # Errors
    /// Propagates safetensors deserialization or shape-mismatch errors.
    pub fn load_lora_bytes(&self, dev: &Device<B>, raw: &[u8]) -> Result<()> {
        let st = SafeTensors::deserialize(raw)?;
        let lora = self.lora_named_parameters();
        for (k, p) in lora {
            let expected = p.data().dims().to_vec();
            let (sh, vals) = read_f32_tensor(&st, &k)?;
            if sh != expected {
                return Err(AudioTrainError::InvalidArg(format!(
                    "LoRA tensor {k} shape mismatch: expected {expected:?}, got {sh:?}"
                )));
            }
            p.set_data(Tensor::from_slice_f32(dev, &vals, sh)?);
        }
        Ok(())
    }

    fn encode_text_embed(
        &self,
        dev: &Device<B>,
        raw_ids: &[Vec<i32>],
        seq_len: usize,
        drop_text: bool,
    ) -> Result<Variable<B>> {
        let bsz = raw_ids.len();
        let mut shifted = vec![0_i32; bsz * seq_len];
        let mut non_zero = vec![0.0_f32; bsz * seq_len];
        for (bi, ids) in raw_ids.iter().enumerate() {
            let n = ids.len().min(seq_len);
            for (t, &id) in ids[..n].iter().enumerate() {
                if id >= 0 {
                    let s_id = (id + 1).min(self.cfg.text_num_embeds as i32);
                    shifted[bi * seq_len + t] = if drop_text { 0 } else { s_id };
                    non_zero[bi * seq_len + t] = 1.0;
                }
            }
        }
        let ids_t = Tensor::from_slice_i32(dev, &shifted, [bsz, seq_len])?;
        let mut h = self.text_embed.forward(&ids_t)?; // [B, N, text_dim]
        let freqs = precompute_text_freqs_cis(self.cfg.text_dim, seq_len);
        let freqs_v = Variable::constant(Tensor::from_slice_f32(
            dev,
            &freqs,
            [1, seq_len, self.cfg.text_dim],
        )?);
        h = h.add(&freqs_v)?;

        // Match F5 `TextEmbedding.forward`: `text_mask = text == 0` is computed BEFORE
        // `if drop_text: text = zeros_like(text)` so unconditional CFG still passes
        // `(text_embed[0] + freqs)` over non-filler positions through the 4 ConvNeXtV2 blocks.
        let keep_mask =
            Variable::constant(Tensor::from_slice_f32(dev, &non_zero, [bsz, seq_len, 1])?);
        h = h.mul(&keep_mask)?;
        for blk in &self.text_blocks {
            h = blk.forward(&h)?.mul(&keep_mask)?;
        }
        Ok(h)
    }

    fn rope_cos_sin(&self, dev: &Device<B>, seq_len: usize) -> Result<(Tensor<B>, Tensor<B>)> {
        let half = self.inv_freq.len();
        let mut cos_v = Vec::with_capacity(seq_len * half);
        let mut sin_v = Vec::with_capacity(seq_len * half);
        for p in 0..seq_len {
            for &inv in &self.inv_freq {
                let ang = (p as f32) * inv;
                cos_v.push(ang.cos());
                sin_v.push(ang.sin());
            }
        }
        let cos = Tensor::from_slice_f32(dev, &cos_v, [seq_len, half])?;
        let sin = Tensor::from_slice_f32(dev, &sin_v, [seq_len, half])?;
        Ok((cos, sin))
    }

    fn forward_core(
        &self,
        x: &Variable<B>,
        cond: &Variable<B>,
        text_embed: &Variable<B>,
        t_emb: &Variable<B>,
        rope_cos: &Tensor<B>,
        rope_sin: &Tensor<B>,
        mask: Option<&Variable<B>>,
    ) -> Result<Variable<B>> {
        let mask_3d = match mask {
            Some(m) => Some(m.unsqueeze(-1)?),
            None => None,
        };
        let attn_bias = match mask {
            Some(m) => {
                let b = m
                    .mul_scalar(-1.0)?
                    .add_scalar(1.0)?
                    .mul_scalar(-1e9)?
                    .unsqueeze(1)?
                    .unsqueeze(1)?;
                Some(b)
            }
            None => None,
        };

        let inp = Variable::cat(&[x, cond, text_embed], -1)?;
        let x0 = self.input_proj.forward(&inp)?;
        let mut pos_h = if let Some(ref m3) = mask_3d {
            x0.mul(m3)?
        } else {
            x0.clone()
        };
        if let Some(ref m3) = mask_3d {
            pos_h = self.conv_pos_0.forward_maybe_mish(&pos_h, false)?.mul(m3)?;
            pos_h = mish(&pos_h)?;
            pos_h = self.conv_pos_2.forward_maybe_mish(&pos_h, false)?.mul(m3)?;
            pos_h = mish(&pos_h)?;
        } else {
            pos_h = self.conv_pos_0.forward_maybe_mish(&pos_h, true)?;
            pos_h = self.conv_pos_2.forward_maybe_mish(&pos_h, true)?;
        }
        let mut h = x0.add(&pos_h)?;

        // Compute `silu(t_emb)` once and share across all 22 DiT blocks + final AdaLN
        let t_silu = t_emb.silu()?;
        for blk in &self.blocks {
            h = blk.forward(
                &h,
                &t_silu,
                rope_cos,
                rope_sin,
                mask_3d.as_ref(),
                attn_bias.as_ref(),
            )?;
        }

        // AdaLayerNorm_Final: scale, shift = chunk(linear(silu(t)), 2) -> fused adaln_modulate
        let mod_out = self.norm_out_linear.forward(&t_silu)?;
        let h_ln = layer_norm(&h, None, None, 1e-6)?;
        let h_norm = adaln_modulate(&h_ln, &mod_out, self.cfg.dim, 0)?;
        Ok(self.proj_out.forward(&h_norm)?)
    }

    /// Profiles a single CFG (`B=2, S=seq_len`) forward step with per-component GPU flushes,
    /// returning `(conv_pos_ms, adaln_ln_ms, qkv_ms, rope_ms, sdpa_ms, out_ms, mlp_ms)`.
    ///
    /// # Errors
    /// Propagates GPU execution errors.
    pub fn profile_one_step(
        &self,
        dev: &Device<B>,
        seq_len: usize,
    ) -> Result<(f32, f32, f32, f32, f32, f32, f32)> {
        no_grad(|| {
            let bsz = 2usize;
            let d = self.cfg.dim;
            let x = Variable::constant(Tensor::zeros(
                dev,
                [bsz, seq_len, self.cfg.mel_dim],
                DType::F32,
            )?);
            let cond = Variable::constant(Tensor::zeros(
                dev,
                [bsz, seq_len, self.cfg.mel_dim],
                DType::F32,
            )?);
            let text_emb = Variable::constant(Tensor::zeros(
                dev,
                [bsz, seq_len, self.cfg.text_dim],
                DType::F32,
            )?);
            let t_emb = self.time_embed.forward_scalars(dev, &[0.5, 0.5])?;
            let t_silu = t_emb.silu()?;
            let (rope_cos, rope_sin) = self.rope_cos_sin(dev, seq_len)?;
            dev.flush()?;

            let t0 = Instant::now();
            let inp = Variable::cat(&[&x, &cond, &text_emb], -1)?;
            let x0 = self.input_proj.forward(&inp)?;
            let mut pos_h = self.conv_pos_0.forward_maybe_mish(&x0, true)?;
            pos_h = self.conv_pos_2.forward_maybe_mish(&pos_h, true)?;
            let mut h = x0.add(&pos_h)?;
            dev.flush()?;
            let conv_pos_ms = t0.elapsed().as_secs_f32() * 1000.0;

            let (mut adaln_ms, mut qkv_ms, mut rope_ms, mut sdpa_ms, mut out_ms, mut mlp_ms) =
                (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
            // Precompute all 22 block modulations once (matching ODE sampling)
            let pre_mods: Vec<Variable<B>> = self
                .blocks
                .iter()
                .map(|blk| Ok(blk.attn_norm_linear.forward(&t_silu)?))
                .collect::<Result<Vec<_>>>()?;
            dev.flush()?;
            for (blk, mod_all) in self.blocks.iter().zip(pre_mods.iter()) {
                let ta = Instant::now();
                let norm_x = layer_norm(&h, None, None, 1e-6)?;
                let norm = adaln_modulate(&norm_x, mod_all, 0, d)?;
                dev.flush()?;
                adaln_ms += ta.elapsed().as_secs_f32() * 1000.0;

                let tq = Instant::now();
                let (q4, k4, v4) = if let Some(ref cache) = blk.infer_cache {
                    let norm2d = norm.data().contiguous()?.reshape([bsz * seq_len, d])?;
                    let qkv_out = norm2d
                        .linear_nt_bias(&cache.qkv_weight, &cache.qkv_bias)?
                        .reshape([bsz, seq_len, 3 * d])?;
                    let qv = Variable::constant(qkv_out);
                    (
                        qv.narrow(-1, 0, d)?
                            .reshape([bsz, seq_len, blk.heads, blk.head_dim])?,
                        qv.narrow(-1, d, d)?
                            .reshape([bsz, seq_len, blk.heads, blk.head_dim])?,
                        qv.narrow(-1, 2 * d, d)?.reshape([
                            bsz,
                            seq_len,
                            blk.heads,
                            blk.head_dim,
                        ])?,
                    )
                } else {
                    (
                        blk.to_q.forward(&norm)?.reshape([
                            bsz,
                            seq_len,
                            blk.heads,
                            blk.head_dim,
                        ])?,
                        blk.to_k.forward(&norm)?.reshape([
                            bsz,
                            seq_len,
                            blk.heads,
                            blk.head_dim,
                        ])?,
                        blk.to_v.forward(&norm)?.reshape([
                            bsz,
                            seq_len,
                            blk.heads,
                            blk.head_dim,
                        ])?,
                    )
                };
                dev.flush()?;
                qkv_ms += tq.elapsed().as_secs_f32() * 1000.0;

                let tr = Instant::now();
                let q = rope_interleaved_bshd(&q4, &rope_cos, &rope_sin)?;
                let k = rope_interleaved_bshd(&k4, &rope_cos, &rope_sin)?;
                dev.flush()?;
                rope_ms += tr.elapsed().as_secs_f32() * 1000.0;

                let ts = Instant::now();
                let use_bf16_sdpa = blk
                    .infer_cache
                    .as_ref()
                    .is_some_and(|c| c.qkv_weight.dtype() == DType::BF16)
                    && q.data()
                        .device()
                        .prim_ops()
                        .has_sdpa_bshd_nax_bf16(blk.head_dim);
                let y4 = if use_bf16_sdpa {
                    let scale = 1.0_f32 / (blk.head_dim as f32).sqrt();
                    let q_bf16 = q.data().to_dtype(DType::BF16)?;
                    let k_bf16 = k.data().to_dtype(DType::BF16)?;
                    let v_bf16 = v4.data().to_dtype(DType::BF16)?;
                    let (o, _) =
                        Tensor::sdpa_bshd_nax_fwd(&q_bf16, &k_bf16, &v_bf16, false, scale)?;
                    Variable::constant(o)
                } else {
                    sdpa_bshd(&q, &k, &v4, None, false, None)?
                };
                dev.flush()?;
                sdpa_ms += ts.elapsed().as_secs_f32() * 1000.0;

                let to = Instant::now();
                let y = y4.reshape([bsz, seq_len, d])?;
                let attn_out = if let Some(ref cache) = blk.infer_cache
                    && let Some(b_out) = blk.to_out.base.bias.as_ref()
                {
                    let y2d = y.data().contiguous()?.reshape([bsz * seq_len, d])?;
                    let w_out = cache
                        .out_weight
                        .as_ref()
                        .cloned()
                        .unwrap_or_else(|| blk.to_out.base.weight.data());
                    Variable::constant(
                        y2d.linear_nt_bias(&w_out, &b_out.data())?
                            .reshape([bsz, seq_len, d])?,
                    )
                } else {
                    blk.to_out.forward(&y)?
                };
                let x_next = gate_residual_add(&h, &attn_out, mod_all, 2 * d)?;
                let norm_ff_base = layer_norm(&x_next, None, None, 1e-6)?;
                let norm_ff = adaln_modulate(&norm_ff_base, mod_all, 3 * d, 4 * d)?;
                dev.flush()?;
                out_ms += to.elapsed().as_secs_f32() * 1000.0;

                let tm = Instant::now();
                let ff_out = if let (Some(b1), Some(b2)) =
                    (blk.ff0.base.bias.as_ref(), blk.ff2.base.bias.as_ref())
                {
                    let w1 = blk
                        .infer_cache
                        .as_ref()
                        .and_then(|c| c.ff0_weight.as_ref())
                        .map(|w| Variable::constant(w.clone()))
                        .unwrap_or_else(|| blk.ff0.base.weight.var());
                    let w2 = blk
                        .infer_cache
                        .as_ref()
                        .and_then(|c| c.ff2_weight.as_ref())
                        .map(|w| Variable::constant(w.clone()))
                        .unwrap_or_else(|| blk.ff2.base.weight.var());
                    gelu_mlp_bias(&norm_ff, &w1, &b1.var(), &w2, &b2.var())?
                } else {
                    blk.ff2.forward(&blk.ff0.forward(&norm_ff)?.gelu()?)?
                };
                h = gate_residual_add(&x_next, &ff_out, mod_all, 5 * d)?;
                dev.flush()?;
                mlp_ms += tm.elapsed().as_secs_f32() * 1000.0;
            }
            Ok((
                conv_pos_ms,
                adaln_ms,
                qkv_ms,
                rope_ms,
                sdpa_ms,
                out_ms,
                mlp_ms,
            ))
        })
    }

    /// Forward velocity prediction `[B, N, 100]` using precomputed `text_embed [B, N, 512]`.
    ///
    /// # Errors
    /// Propagates tensor/autograd execution errors.
    pub fn forward_with_text_embed(
        &self,
        x: &Variable<B>,
        cond: &Variable<B>,
        text_embed: &Variable<B>,
        t_vals: &[f32],
        mask: Option<&Variable<B>>,
    ) -> Result<Variable<B>> {
        let dims = x.dims();
        if dims.len() != 3 || dims[0] == 0 || dims[1] == 0 || dims[2] != self.cfg.mel_dim {
            return Err(AudioTrainError::InvalidArg(format!(
                "forward_with_text_embed expects x [B, T, {}] with B,T > 0, got {dims:?}",
                self.cfg.mel_dim
            )));
        }
        if t_vals.len() != dims[0] {
            return Err(AudioTrainError::InvalidArg(format!(
                "t_vals length ({}) must match batch size ({})",
                t_vals.len(),
                dims[0]
            )));
        }
        let dev = x.device();
        let seq_len = dims[1];
        let t_emb = self.time_embed.forward_scalars(dev, t_vals)?;
        let (rope_cos, rope_sin) = self.rope_cos_sin(dev, seq_len)?;
        self.forward_core(x, cond, text_embed, &t_emb, &rope_cos, &rope_sin, mask)
    }

    /// Generates target 100-bin Log-Mel `[1, gen_len, 100]` using F5-TTS Sway/EPSS Euler ODE
    /// + Classifier-Free Guidance (`pred + (pred - null) * cfg_strength`), slicing off the prompt.
    ///
    /// # Errors
    /// Propagates tensor/autograd execution errors.
    pub fn sample_mel(
        &self,
        ref_mel: &Tensor<B>,
        full_text_ids: &[i32],
        total_duration: usize,
        n_steps: usize,
        cfg_strength: f32,
        sway_coef: f32,
        seed: u64,
    ) -> Result<Variable<B>> {
        let (mel, _) = self.sample_mel_profiled(
            ref_mel,
            full_text_ids,
            total_duration,
            n_steps,
            cfg_strength,
            sway_coef,
            true,
            seed,
        )?;
        Ok(mel)
    }

    /// High-throughput ODE sampling with explicit EPSS toggle and stage timing profile.
    ///
    /// # Errors
    /// Propagates tensor/autograd execution errors.
    pub fn sample_mel_profiled(
        &self,
        ref_mel: &Tensor<B>,
        full_text_ids: &[i32],
        total_duration: usize,
        n_steps: usize,
        cfg_strength: f32,
        sway_coef: f32,
        use_epss: bool,
        seed: u64,
    ) -> Result<(Variable<B>, SampleProfile)> {
        self.sample_mel_with_options(
            ref_mel,
            full_text_ids,
            total_duration,
            n_steps,
            cfg_strength,
            sway_coef,
            SampleOptions {
                use_epss,
                ..SampleOptions::default()
            },
            seed,
        )
    }

    /// High-throughput ODE sampling supporting precomputed timestep modulations, Tail CFG-Skip,
    /// and TeaCache residual reuse across smooth DiT steps.
    ///
    /// # Errors
    /// Propagates tensor/autograd execution errors.
    pub fn sample_mel_with_options(
        &self,
        ref_mel: &Tensor<B>,
        full_text_ids: &[i32],
        total_duration: usize,
        n_steps: usize,
        cfg_strength: f32,
        sway_coef: f32,
        opts: SampleOptions,
        seed: u64,
    ) -> Result<(Variable<B>, SampleProfile)> {
        no_grad(|| {
            let t_prep = Instant::now();
            let ref_dims = ref_mel.dims();
            if ref_dims.len() != 3 || ref_dims[0] != 1 || ref_dims[2] != self.cfg.mel_dim {
                return Err(AudioTrainError::InvalidArg(format!(
                    "sample_mel expects ref_mel [1, T_ref, {}], got {ref_dims:?}",
                    self.cfg.mel_dim
                )));
            }
            if n_steps == 0 {
                return Err(AudioTrainError::InvalidArg(
                    "sample_mel requires n_steps >= 1".into(),
                ));
            }
            let dev = ref_mel.device();
            let ref_len = ref_dims[1];
            let duration = total_duration
                .max(ref_len + 16)
                .max(full_text_ids.len() + 2);

            let pad_after = duration - ref_len;
            let cond_full = ref_mel.pad(&[(0, 0), (0, pad_after), (0, 0)], 0.0)?;
            let cond_v = Variable::constant(cond_full);
            let zero_cond = Variable::constant(Tensor::zeros(
                dev,
                [1, duration, self.cfg.mel_dim],
                DType::F32,
            )?);

            let ids_batch = vec![full_text_ids.to_vec()];
            let text_cond = self.encode_text_embed(dev, &ids_batch, duration, false)?;
            let use_cfg = cfg_strength > 1e-5;
            let (cond_pair, text_pair) = if use_cfg {
                let text_uncond = self.encode_text_embed(dev, &ids_batch, duration, true)?;
                (
                    Some(Variable::cat(&[&cond_v, &zero_cond], 0)?),
                    Some(Variable::cat(&[&text_cond, &text_uncond], 0)?),
                )
            } else {
                (None, None)
            };

            // Precompute RoPE tables, timestep embeddings, and ALL 22 blocks' `attn_norm_linear`
            // modulations ONCE outside the ODE loop (16x less DRAM traffic for modulation weights).
            let (rope_cos, rope_sin) = self.rope_cos_sin(dev, duration)?;
            let ts = epss_timesteps(n_steps, opts.use_epss, sway_coef);
            let actual_steps = ts.len().saturating_sub(1);
            let step_t_vals: Vec<f32> = ts[..actual_steps].to_vec();
            let all_t_emb = self.time_embed.forward_scalars(dev, &step_t_vals)?;
            let all_t_silu = all_t_emb.silu()?;
            let pre_mods: Vec<Variable<B>> = self
                .blocks
                .iter()
                .map(|blk| Ok(blk.attn_norm_linear.forward(&all_t_silu)?))
                .collect::<Result<Vec<_>>>()?;
            let pre_norm_out = self.norm_out_linear.forward(&all_t_silu)?;

            let mut rng = StdRng::seed_from_u64(seed);
            let y0 = sample_randn_vec(duration * self.cfg.mel_dim, &mut rng);
            let mut x = Variable::constant(Tensor::from_slice_f32(
                dev,
                &y0,
                [1, duration, self.cfg.mel_dim],
            )?);
            let prep_ms = t_prep.elapsed().as_secs_f32() * 1000.0;

            let t_ode = Instant::now();
            let mut prev_mod_inp0: Option<Tensor<B>> = None;
            let mut prev_residual: Option<Tensor<B>> = None;
            let mut prev_batch: usize = 0;
            let mut accum_rel_l1 = 0.0_f32;
            let mut tea_skipped = 0usize;
            let mut cfg_skipped = 0usize;
            let d = self.cfg.dim;

            for i in 0..actual_steps {
                let dt = ts[i + 1] - ts[i];
                if dt <= 1e-6 {
                    continue;
                }
                let step_use_cfg = use_cfg && (i == 0 || i + opts.cfg_skip_tail < actual_steps);
                if use_cfg && !step_use_cfg {
                    cfg_skipped += 1;
                }
                let (x_in, c_in, txt_in, bsz) = if step_use_cfg
                    && let (Some(cp), Some(tp)) = (cond_pair.as_ref(), text_pair.as_ref())
                {
                    (Variable::cat(&[&x, &x], 0)?, cp.clone(), tp.clone(), 2usize)
                } else {
                    (x.clone(), cond_v.clone(), text_cond.clone(), 1usize)
                };

                // Input projection + BF16 NAX ConvPositionEmbedding
                let inp = Variable::cat(&[&x_in, &c_in, &txt_in], -1)?;
                let x0 = self.input_proj.forward(&inp)?;
                let mut pos_h = self.conv_pos_0.forward_maybe_mish(&x0, true)?;
                pos_h = self.conv_pos_2.forward_maybe_mish(&pos_h, true)?;
                let h_in = x0.add(&pos_h)?;

                // Slice precomputed block-0 modulation (when depth > 0)
                let m0 = if let Some(pm0) = pre_mods.first() {
                    let m0_1 = pm0.narrow(0, i, 1)?;
                    Some(if bsz == 2 {
                        Variable::cat(&[&m0_1, &m0_1], 0)?
                    } else {
                        m0_1
                    })
                } else {
                    None
                };

                // Optional TeaCache check on block-0 modulated input (never skip step 0 or last)
                let allow_tea = opts.tea_cache_thresh > 0.0 && i > 0 && i + 1 < actual_steps;
                let mut pre_norm_b0: Option<Variable<B>> = None;
                let mut reused = false;
                let h_out = if allow_tea && let Some(m0_ref) = m0.as_ref() {
                    let norm_x0 = layer_norm(&h_in, None, None, 1e-6)?;
                    let mod_inp0 = adaln_modulate(&norm_x0, m0_ref, 0, d)?;
                    let reused_h = if prev_batch == bsz
                        && let (Some(prev_m), Some(res)) =
                            (prev_mod_inp0.as_ref(), prev_residual.as_ref())
                    {
                        let diff_mean =
                            mod_inp0.data().sub(prev_m)?.abs()?.mean_all()?.item_f32()?;
                        let base_mean = prev_m.abs()?.mean_all()?.item_f32()?.max(1e-6);
                        let rel_l1 = diff_mean / base_mean;
                        if accum_rel_l1 + rel_l1 < opts.tea_cache_thresh {
                            accum_rel_l1 += rel_l1;
                            prev_mod_inp0 = Some(mod_inp0.data().clone());
                            tea_skipped += 1;
                            reused = true;
                            Some(Variable::constant(h_in.data().add(res)?))
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    if let Some(cached_h) = reused_h {
                        cached_h
                    } else {
                        pre_norm_b0 = Some(mod_inp0);
                        h_in.clone()
                    }
                } else {
                    h_in.clone()
                };

                let h_final = if reused {
                    h_out
                } else {
                    let mut h = h_in.clone();
                    for (bi, blk) in self.blocks.iter().enumerate() {
                        let mod_all = if bi == 0
                            && let Some(m0_val) = m0.as_ref()
                        {
                            m0_val.clone()
                        } else {
                            let m1 = pre_mods[bi].narrow(0, i, 1)?;
                            if bsz == 2 {
                                Variable::cat(&[&m1, &m1], 0)?
                            } else {
                                m1
                            }
                        };
                        let pre_n = if bi == 0 { pre_norm_b0.as_ref() } else { None };
                        h = blk.forward_with_mod(
                            &h, &mod_all, pre_n, &rope_cos, &rope_sin, None, None,
                        )?;
                    }
                    if opts.tea_cache_thresh > 0.0
                        && let Some(ref m0_ref) = m0
                    {
                        let mod_inp0_save = if let Some(pn) = pre_norm_b0 {
                            pn.data().clone()
                        } else {
                            let norm_x0 = layer_norm(&h_in, None, None, 1e-6)?;
                            adaln_modulate(&norm_x0, m0_ref, 0, d)?.data().clone()
                        };
                        prev_residual = Some(h.data().sub(h_in.data())?);
                        prev_mod_inp0 = Some(mod_inp0_save);
                        prev_batch = bsz;
                        accum_rel_l1 = 0.0;
                    }
                    h
                };

                let mo_1 = pre_norm_out.narrow(0, i, 1)?;
                let mod_out = if bsz == 2 {
                    Variable::cat(&[&mo_1, &mo_1], 0)?
                } else {
                    mo_1
                };
                let h_ln = layer_norm(&h_final, None, None, 1e-6)?;
                let h_norm = adaln_modulate(&h_ln, &mod_out, d, 0)?;
                let vp = self.proj_out.forward(&h_norm)?;

                let v = if step_use_cfg {
                    let pred = vp.narrow(0, 0, 1)?;
                    let null_pred = vp.narrow(0, 1, 1)?;
                    pred.add(&pred.sub(&null_pred)?.mul_scalar(cfg_strength)?)?
                } else {
                    vp
                };
                x = x.add(&v.mul_scalar(dt)?)?;
            }
            let out = x.narrow(1, ref_len, duration - ref_len)?;
            // Flush device so `ode_ms` reflects actual GPU completion time
            let _ = out.data().device().flush();
            let ode_ms = t_ode.elapsed().as_secs_f32() * 1000.0;
            Ok((
                out,
                SampleProfile {
                    prep_ms,
                    ode_ms,
                    steps: actual_steps,
                    total_frames: duration,
                    tea_skipped,
                    cfg_skipped,
                },
            ))
        })
    }

    /// Computes exact F5-TTS span-infilling OT-CFM training loss (`frac_lengths in [0.7, 1.0]`,
    /// `audio_drop_prob = 0.3`, `cond_drop_prob = 0.2`) for LoRA or full fine-tuning.
    ///
    /// # Errors
    /// Propagates tensor/autograd execution errors.
    pub fn cfm_infill_loss(
        &self,
        target_mel: &Tensor<B>,
        raw_text_ids: &[Vec<i32>],
        valid_lens: &[usize],
        rng: &mut StdRng,
    ) -> Result<Variable<B>> {
        let dev = target_mel.device();
        let dims = target_mel.dims();
        if dims.len() != 3 || dims[0] == 0 || dims[1] == 0 || dims[2] != self.cfg.mel_dim {
            return Err(AudioTrainError::InvalidArg(format!(
                "cfm_infill_loss expects target_mel [B, T, {}] with B,T > 0, got {dims:?}",
                self.cfg.mel_dim
            )));
        }
        let (bsz, seq_len) = (dims[0], dims[1]);
        if raw_text_ids.len() != bsz {
            return Err(AudioTrainError::InvalidArg(format!(
                "raw_text_ids length ({}) must match batch size ({bsz})",
                raw_text_ids.len()
            )));
        }
        if valid_lens.len() != bsz {
            return Err(AudioTrainError::InvalidArg(format!(
                "valid_lens length ({}) must match batch size ({bsz})",
                valid_lens.len()
            )));
        }
        for (bi, &vlen) in valid_lens.iter().enumerate() {
            if vlen == 0 || vlen > seq_len {
                return Err(AudioTrainError::InvalidArg(format!(
                    "valid_lens[{bi}]={vlen} must be in 1..={seq_len}"
                )));
            }
        }

        let mut valid_mask_v = vec![0.0_f32; bsz * seq_len];
        let mut span_mask_v = vec![0.0_f32; bsz * seq_len];
        let mut keep_cond_v = vec![0.0_f32; bsz * seq_len];
        for (bi, &vl) in valid_lens.iter().enumerate() {
            let frac: f32 = rng.random_range(0.7_f32..=1.0_f32);
            let span_len = ((vl as f32 * frac) as usize).clamp(1, vl);
            let start = if vl > span_len {
                rng.random_range(0..=(vl - span_len))
            } else {
                0
            };
            let end = start + span_len;
            for t in 0..vl {
                valid_mask_v[bi * seq_len + t] = 1.0;
                if t >= start && t < end {
                    span_mask_v[bi * seq_len + t] = 1.0;
                } else {
                    keep_cond_v[bi * seq_len + t] = 1.0;
                }
            }
        }

        let mut drop_audio_cond = rng.random_range(0.0_f32..1.0_f32) < 0.30;
        let drop_text = if rng.random_range(0.0_f32..1.0_f32) < 0.20 {
            drop_audio_cond = true;
            true
        } else {
            false
        };

        let cond_t = if drop_audio_cond {
            Tensor::zeros(dev, [bsz, seq_len, self.cfg.mel_dim], DType::F32)?
        } else {
            let kc = Tensor::from_slice_f32(dev, &keep_cond_v, [bsz, seq_len, 1])?;
            target_mel.mul(&kc)?
        };

        let mut t_vals = Vec::with_capacity(bsz);
        for bi in 0..bsz {
            let u: f32 = rng.random_range(0.0_f32..1.0_f32);
            t_vals.push(((bi as f32 + u) / bsz as f32).clamp(1e-4, 1.0 - 1e-4));
        }
        let x0_v = sample_randn_vec(bsz * seq_len * self.cfg.mel_dim, rng);
        let x0 = Tensor::from_slice_f32(dev, &x0_v, [bsz, seq_len, self.cfg.mel_dim])?;
        let t_t = Tensor::from_slice_f32(dev, &t_vals, [bsz, 1, 1])?;
        let one_minus_t = t_t.mul_scalar(-1.0)?.add_scalar(1.0)?;
        let x_t = x0.mul(&one_minus_t)?.add(&target_mel.mul(&t_t)?)?;
        let flow = target_mel.sub(&x0)?;

        let text_emb = self.encode_text_embed(dev, raw_text_ids, seq_len, drop_text)?;
        // When all samples in the micro-batch share identical length, skip padding bias so
        // `sdpa_bshd` hits the Metal 4 NAX FlashAttention-2 fast path during training too!
        let all_full = valid_lens.iter().all(|&vl| vl >= seq_len);
        let valid_m = if all_full {
            None
        } else {
            Some(Variable::constant(Tensor::from_slice_f32(
                dev,
                &valid_mask_v,
                [bsz, seq_len],
            )?))
        };
        let v_pred = self.forward_with_text_embed(
            &Variable::constant(x_t),
            &Variable::constant(cond_t),
            &text_emb,
            &t_vals,
            valid_m.as_ref(),
        )?;

        let span_m3 = Variable::constant(Tensor::from_slice_f32(
            dev,
            &span_mask_v,
            [bsz, seq_len, 1],
        )?);
        let diff_sq = v_pred.sub(&Variable::constant(flow))?.square()?;
        let num = diff_sq.mul(&span_m3)?.sum_all()?;
        let denom = span_m3
            .sum_all()?
            .clamp(1.0, f32::MAX)?
            .mul_scalar(self.cfg.mel_dim as f32)?;
        Ok(num.div(&denom)?)
    }

    /// Computes CFG-baked few-step trajectory distillation loss (`B=1` conditional student LoRA
    /// matching `teacher_substeps` CFG-guided Euler sub-steps of a frozen `teacher` along the
    /// target `student_steps` Sway/EPSS schedule).
    ///
    /// At inference time, the distilled LoRA runs with `steps = student_steps` and `cfg = 0.0`
    /// (`B = 1` conditional only), cutting total NFEs by `4x-6x` (e.g. 6 NFEs vs 32 NFEs).
    ///
    /// # Errors
    /// Propagates validation or GPU execution errors.
    pub fn cfm_distill_loss(
        &self,
        teacher: &Self,
        target_mel: &Tensor<B>,
        raw_text_ids: &[Vec<i32>],
        valid_lens: &[usize],
        student_steps: usize,
        teacher_substeps: usize,
        teacher_cfg: f32,
        sway_coef: f32,
        use_epss: bool,
        rng: &mut StdRng,
    ) -> Result<Variable<B>> {
        let dev = target_mel.device();
        let dims = target_mel.dims();
        if dims.len() != 3 || dims[0] == 0 || dims[1] == 0 || dims[2] != self.cfg.mel_dim {
            return Err(AudioTrainError::InvalidArg(format!(
                "cfm_distill_loss expects target_mel [B, T, {}] with B,T > 0, got {dims:?}",
                self.cfg.mel_dim
            )));
        }
        let (bsz, seq_len) = (dims[0], dims[1]);
        if raw_text_ids.len() != bsz || valid_lens.len() != bsz {
            return Err(AudioTrainError::InvalidArg(format!(
                "batch size mismatch: target={bsz}, text={}, lens={}",
                raw_text_ids.len(),
                valid_lens.len()
            )));
        }
        if student_steps == 0 || teacher_substeps == 0 {
            return Err(AudioTrainError::InvalidArg(
                "student_steps and teacher_substeps must be >= 1".into(),
            ));
        }
        if !teacher_cfg.is_finite() || teacher_cfg < 0.0 {
            return Err(AudioTrainError::InvalidArg(format!(
                "teacher_cfg must be finite and >= 0.0, got {teacher_cfg}"
            )));
        }
        for (bi, &vlen) in valid_lens.iter().enumerate() {
            if vlen == 0 || vlen > seq_len {
                return Err(AudioTrainError::InvalidArg(format!(
                    "valid_lens[{bi}]={vlen} must be in 1..={seq_len}"
                )));
            }
        }

        let mut valid_mask_v = vec![0.0_f32; bsz * seq_len];
        let mut span_mask_v = vec![0.0_f32; bsz * seq_len];
        let mut keep_cond_v = vec![0.0_f32; bsz * seq_len];
        for (bi, &vl) in valid_lens.iter().enumerate() {
            let frac: f32 = rng.random_range(0.7_f32..=1.0_f32);
            let span_len = ((vl as f32 * frac) as usize).clamp(1, vl);
            let start = if vl > span_len {
                rng.random_range(0..=(vl - span_len))
            } else {
                0
            };
            let end = start + span_len;
            for t in 0..vl {
                valid_mask_v[bi * seq_len + t] = 1.0;
                if t >= start && t < end {
                    span_mask_v[bi * seq_len + t] = 1.0;
                } else {
                    keep_cond_v[bi * seq_len + t] = 1.0;
                }
            }
        }

        let kc = Tensor::from_slice_f32(dev, &keep_cond_v, [bsz, seq_len, 1])?;
        let cond_t = target_mel.mul(&kc)?;

        // Sample one student interval `[t_start, t_end]` on the exact inference Sway/EPSS schedule
        // (shared across the micro-batch so teacher sub-steps run vectorized in lockstep).
        let ts = epss_timesteps(student_steps, use_epss, sway_coef);
        let n_intervals = ts.len().saturating_sub(1).max(1);
        let k_idx = rng.random_range(0..n_intervals);
        let t_start = ts[k_idx];
        let t_end = ts[k_idx + 1];
        let dt = (t_end - t_start).max(1e-4);
        let sub_dt = dt / (teacher_substeps as f32);

        let x0_v = sample_randn_vec(bsz * seq_len * self.cfg.mel_dim, rng);
        let x0 = Tensor::from_slice_f32(dev, &x0_v, [bsz, seq_len, self.cfg.mel_dim])?;
        let x_start = x0
            .mul_scalar(1.0 - t_start)?
            .add(&target_mel.mul_scalar(t_start)?)?;

        let all_full = valid_lens.iter().all(|&vl| vl >= seq_len);
        let valid_m = if all_full {
            None
        } else {
            Some(Variable::constant(Tensor::from_slice_f32(
                dev,
                &valid_mask_v,
                [bsz, seq_len],
            )?))
        };

        // Frozen teacher executes `teacher_substeps` CFG-guided Euler steps from `t_start -> t_end`
        let v_target = no_grad(|| -> Result<Tensor<B>> {
            let zero_cond = Variable::constant(Tensor::zeros(
                dev,
                [bsz, seq_len, self.cfg.mel_dim],
                DType::F32,
            )?);
            let cond_v = Variable::constant(cond_t.clone());
            let t_text_cond = teacher.encode_text_embed(dev, raw_text_ids, seq_len, false)?;
            let use_cfg = teacher_cfg > 1e-5;
            let (cond_pair, text_pair, valid_pair) = if use_cfg {
                let t_text_uncond = teacher.encode_text_embed(dev, raw_text_ids, seq_len, true)?;
                let vp = match valid_m.as_ref() {
                    Some(vm) => Some(Variable::cat(&[vm, vm], 0)?),
                    None => None,
                };
                (
                    Some(Variable::cat(&[&cond_v, &zero_cond], 0)?),
                    Some(Variable::cat(&[&t_text_cond, &t_text_uncond], 0)?),
                    vp,
                )
            } else {
                (None, None, None)
            };

            let (rope_cos, rope_sin) = teacher.rope_cos_sin(dev, seq_len)?;
            let mut x_cur = Variable::constant(x_start.clone());
            for s in 0..teacher_substeps {
                let t_sub = (t_start + (s as f32) * sub_dt).clamp(0.0, 1.0);
                let v_step = if use_cfg
                    && let (Some(cp), Some(tp)) = (cond_pair.as_ref(), text_pair.as_ref())
                {
                    let x_pair = Variable::cat(&[&x_cur, &x_cur], 0)?;
                    let t_vals_2b = vec![t_sub; bsz * 2];
                    let t_emb = teacher.time_embed.forward_scalars(dev, &t_vals_2b)?;
                    let vp = teacher.forward_core(
                        &x_pair,
                        cp,
                        tp,
                        &t_emb,
                        &rope_cos,
                        &rope_sin,
                        valid_pair.as_ref(),
                    )?;
                    let pred = vp.narrow(0, 0, bsz)?;
                    let null_pred = vp.narrow(0, bsz, bsz)?;
                    pred.add(&pred.sub(&null_pred)?.mul_scalar(teacher_cfg)?)?
                } else {
                    let t_vals_b = vec![t_sub; bsz];
                    let t_emb = teacher.time_embed.forward_scalars(dev, &t_vals_b)?;
                    teacher.forward_core(
                        &x_cur,
                        &cond_v,
                        &t_text_cond,
                        &t_emb,
                        &rope_cos,
                        &rope_sin,
                        valid_m.as_ref(),
                    )?
                };
                x_cur = x_cur.add(&v_step.mul_scalar(sub_dt)?)?;
            }
            let delta = x_cur.data().sub(&x_start)?;
            Ok(delta.mul_scalar(1.0 / dt)?)
        })?;

        // Student runs a single conditional (`B = bsz`) forward pass at `t_start`
        let student_text_emb = self.encode_text_embed(dev, raw_text_ids, seq_len, false)?;
        let t_vals = vec![t_start; bsz];
        let v_pred = self.forward_with_text_embed(
            &Variable::constant(x_start),
            &Variable::constant(cond_t),
            &student_text_emb,
            &t_vals,
            valid_m.as_ref(),
        )?;

        let span_m3 = Variable::constant(Tensor::from_slice_f32(
            dev,
            &span_mask_v,
            [bsz, seq_len, 1],
        )?);
        let diff_sq = v_pred.sub(&Variable::constant(v_target))?.square()?;
        let num = diff_sq.mul(&span_m3)?.sum_all()?;
        let denom = span_m3
            .sum_all()?
            .clamp(1.0, f32::MAX)?
            .mul_scalar(self.cfg.mel_dim as f32)?;
        Ok(num.div(&denom)?)
    }
}

impl<B: PrimBackend> Module<B> for F5DiT<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.time_embed
            .named_parameters(&join_prefix(prefix, "time_embed"), out);
        self.text_embed
            .named_parameters(&join_prefix(prefix, "text_embed"), out);
        for (i, blk) in self.text_blocks.iter().enumerate() {
            blk.named_parameters(&join_prefix(prefix, &format!("text_blocks.{i}")), out);
        }
        self.input_proj
            .named_parameters(&join_prefix(prefix, "input_proj"), out);
        out.insert(
            join_prefix(prefix, "conv_pos_0.weight_dkg"),
            self.conv_pos_0.weight_dkg.clone(),
        );
        out.insert(
            join_prefix(prefix, "conv_pos_0.bias"),
            self.conv_pos_0.bias.clone(),
        );
        out.insert(
            join_prefix(prefix, "conv_pos_2.weight_dkg"),
            self.conv_pos_2.weight_dkg.clone(),
        );
        out.insert(
            join_prefix(prefix, "conv_pos_2.bias"),
            self.conv_pos_2.bias.clone(),
        );
        for (i, blk) in self.blocks.iter().enumerate() {
            let p = join_prefix(prefix, &format!("blocks.{i}"));
            blk.attn_norm_linear
                .named_parameters(&join_prefix(&p, "attn_norm"), out);
            blk.to_q
                .named_parameters(&join_prefix(&p, "attn.to_q"), out);
            blk.to_k
                .named_parameters(&join_prefix(&p, "attn.to_k"), out);
            blk.to_v
                .named_parameters(&join_prefix(&p, "attn.to_v"), out);
            blk.to_out
                .named_parameters(&join_prefix(&p, "attn.to_out"), out);
            blk.ff0.named_parameters(&join_prefix(&p, "ff.0"), out);
            blk.ff2.named_parameters(&join_prefix(&p, "ff.2"), out);
        }
        self.norm_out_linear
            .named_parameters(&join_prefix(prefix, "norm_out"), out);
        self.proj_out
            .named_parameters(&join_prefix(prefix, "proj_out"), out);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use tensa_cpu::CpuContext;

    use super::*;

    #[test]
    fn test_prepare_for_eval_bf16_preserves_exact_fp32_base_weights() -> Result<()> {
        let dev = Device::new(Arc::new(CpuContext::new()))?;
        let cfg = F5Config {
            dim: 32,
            depth: 1,
            heads: 2,
            dim_head: 16,
            ff_mult: 2,
            text_dim: 16,
            conv_layers: 1,
            text_num_embeds: 64,
            mel_dim: 8,
        };
        let lora = LoraConfig {
            rank: 4,
            alpha: 8.0,
        };
        let mut model = F5DiT::new(&dev, cfg, lora)?;

        // Seed non-zero LoRA B weights so merge/unmerge adds/subtracts a real delta.
        for (name, p) in model.lora_named_parameters() {
            if name.ends_with(".lora_b") {
                let n = p.data().numel();
                let vals: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.13).sin() * 0.1).collect();
                p.set_data(Tensor::from_slice_f32(
                    &dev,
                    &vals,
                    p.data().dims().to_vec(),
                )?);
            }
        }

        let before_out = model.blocks[0].to_out.base.weight.data().to_vec_f32()?;
        let before_ff0 = model.blocks[0].ff0.base.weight.data().to_vec_f32()?;
        let before_ff2 = model.blocks[0].ff2.base.weight.data().to_vec_f32()?;

        // Reversible BF16 eval must NOT round FP32 base weights.
        model.prepare_for_eval(true)?;
        assert_eq!(
            model.blocks[0].to_out.base.weight.data().dtype(),
            DType::F32
        );
        assert_eq!(
            model.blocks[0]
                .infer_cache
                .as_ref()
                .and_then(|c| c.out_weight.as_ref())
                .map(Tensor::dtype),
            Some(DType::BF16)
        );
        model.unmerge_for_training()?;

        for (label, before, after) in [
            (
                "to_out",
                before_out,
                model.blocks[0].to_out.base.weight.data().to_vec_f32()?,
            ),
            (
                "ff0",
                before_ff0,
                model.blocks[0].ff0.base.weight.data().to_vec_f32()?,
            ),
            (
                "ff2",
                before_ff2,
                model.blocks[0].ff2.base.weight.data().to_vec_f32()?,
            ),
        ] {
            let max_err = before
                .iter()
                .zip(after.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_err < 1e-6,
                "{label} FP32 base drifted across BF16 eval/unmerge: max_err={max_err}"
            );
        }

        // Standalone destructive BF16 inference must fail closed if unmerge is attempted.
        model.prepare_for_inference(true)?;
        assert!(model.unmerge_for_training().is_err());
        Ok(())
    }

    #[test]
    fn test_load_hf_rejects_malformed_conv_shapes_without_panicking() -> Result<()> {
        let dev = Device::new(Arc::new(CpuContext::new()))?;
        let cfg = F5Config {
            dim: 32,
            depth: 1,
            heads: 2,
            dim_head: 16,
            ff_mult: 2,
            text_dim: 16,
            conv_layers: 1,
            text_num_embeds: 64,
            mel_dim: 8,
        };
        let tmp = tempfile::tempdir()?;
        let ckpt_path = tmp.path().join("bad_conv.safetensors");

        // Build a minimal safetensors whose `dwconv.weight` is undersized ([16, 1, 3] instead of
        // [16, 1, 7]); `load_hf` must return an error instead of panicking on slice indexing.
        let tensors: Vec<(&str, Vec<usize>)> = vec![
            ("transformer.time_embed.time_mlp.0.weight", vec![32, 256]),
            ("transformer.time_embed.time_mlp.0.bias", vec![32]),
            ("transformer.time_embed.time_mlp.2.weight", vec![32, 32]),
            ("transformer.time_embed.time_mlp.2.bias", vec![32]),
            ("transformer.text_embed.text_embed.weight", vec![65, 16]),
            (
                "transformer.text_embed.text_blocks.0.dwconv.weight",
                vec![16, 1, 3],
            ),
        ];
        let buffers: Vec<(&str, Vec<usize>, Vec<u8>)> = tensors
            .into_iter()
            .map(|(k, sh)| {
                let n: usize = sh.iter().product();
                (k, sh, vec![0u8; n * 4])
            })
            .collect();
        let views: Vec<(&str, safetensors::tensor::TensorView<'_>)> = buffers
            .iter()
            .map(|(k, sh, bytes)| {
                safetensors::tensor::TensorView::new(safetensors::Dtype::F32, sh.clone(), bytes)
                    .map(|tv| (*k, tv))
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        fs::write(&ckpt_path, safetensors::serialize(views, None)?)?;

        let err = F5DiT::load_hf(&dev, &ckpt_path, cfg, LoraConfig::default())
            .expect_err("undersized dwconv.weight must fail with shape error");
        assert!(
            err.to_string().contains("shape mismatch"),
            "unexpected error: {err}"
        );
        Ok(())
    }

    #[test]
    fn test_cfm_infill_loss_validates_short_sequences_and_mismatched_lens() -> Result<()> {
        let dev = Device::new(Arc::new(CpuContext::new()))?;
        let cfg = F5Config {
            dim: 32,
            depth: 1,
            heads: 2,
            dim_head: 16,
            ff_mult: 2,
            text_dim: 16,
            conv_layers: 1,
            text_num_embeds: 64,
            mel_dim: 8,
        };
        let model = F5DiT::new(&dev, cfg, LoraConfig::default())?;
        let mut rng = StdRng::seed_from_u64(7);

        // Short sequence (seq_len=3 < 4) must succeed cleanly without panicking.
        let short_mel = Tensor::zeros(&dev, [1, 3, 8], DType::F32)?;
        let loss = model.cfm_infill_loss(&short_mel, &[vec![1, 2]], &[3], &mut rng)?;
        assert!(loss.data().item_f32()?.is_finite());

        // Mismatched batch/length arrays or out-of-range valid_lens must return Err.
        assert!(
            model
                .cfm_infill_loss(&short_mel, &[vec![1]], &[3, 3], &mut rng)
                .is_err()
        );
        assert!(
            model
                .cfm_infill_loss(&short_mel, &[vec![1]], &[0], &mut rng)
                .is_err()
        );
        assert!(
            model
                .cfm_infill_loss(&short_mel, &[vec![1]], &[4], &mut rng)
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn test_cfm_distill_loss_backward_and_validation() -> Result<()> {
        let dev = Device::new(Arc::new(CpuContext::new()))?;
        let cfg = F5Config {
            dim: 32,
            depth: 1,
            heads: 2,
            dim_head: 16,
            ff_mult: 2,
            text_dim: 16,
            conv_layers: 1,
            text_num_embeds: 64,
            mel_dim: 8,
        };
        let lora = LoraConfig {
            rank: 4,
            alpha: 8.0,
        };
        let mut teacher = F5DiT::new(&dev, cfg.clone(), lora)?;
        teacher.prepare_for_inference(false)?;
        let student = F5DiT::new(&dev, cfg, lora)?;
        let trainable = student.freeze_base_for_lora();

        let mel = Tensor::rand_range(&dev, [1, 16, 8], -4.0, 0.0)?;
        let mut rng = StdRng::seed_from_u64(11);
        let loss = student.cfm_distill_loss(
            &teacher,
            &mel,
            &[vec![1, 2, 3, 4]],
            &[16],
            6,
            2,
            2.0,
            -1.0,
            true,
            &mut rng,
        )?;
        assert!(loss.data().item_f32()?.is_finite());
        loss.backward()?;
        assert!(trainable.iter().all(|p| p.grad().is_some()));

        // Invalid hyperparameters must fail closed
        assert!(
            student
                .cfm_distill_loss(
                    &teacher,
                    &mel,
                    &[vec![1]],
                    &[16],
                    0,
                    2,
                    2.0,
                    -1.0,
                    true,
                    &mut rng
                )
                .is_err()
        );
        assert!(
            student
                .cfm_distill_loss(
                    &teacher,
                    &mel,
                    &[vec![1]],
                    &[16],
                    6,
                    0,
                    2.0,
                    -1.0,
                    true,
                    &mut rng
                )
                .is_err()
        );
        Ok(())
    }
}

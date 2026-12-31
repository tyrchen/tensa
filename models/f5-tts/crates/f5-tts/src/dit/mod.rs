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

mod block;
mod config;
mod io;
mod sample;
#[cfg(test)]
mod tests;
mod train;

use std::{collections::BTreeMap, f32::consts::PI};

use rand::{Rng, rngs::StdRng};
use tensa_audio_train::{AudioTrainError, Result};
use tensa_autograd::{Variable, adaln_modulate, layer_norm, mish};
#[cfg(doc)]
use tensa_nn::LoraLinear;
use tensa_nn::{
    ConvNeXtV2Block, Embedding, Linear, LoraConfig, Module, Parameter, SinusoidalTimeEmbedding,
    join_prefix,
};
use tensa_tensor::{Device, PrimBackend, Tensor};

use self::block::{DiTBlock, GroupedConv1d31};
pub use self::config::{
    F5Config, MEL_LOG_FLOOR, PreparedRef, SampleOptions, SampleProfile, epss_timesteps,
    vocos_mel_f5,
};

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

//! Chotu-TTS v0.3 / Pro 80 Hz neural acoustic predictor (`LoopedXSASWABlock` + `ChotuV03Predictor`).
//!
//! 100% GPU-resident `tensa-autograd` implementation running identically on Metal and CUDA.
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};

use tensa_autograd::Variable;
use tensa_nn::{Embedding, LayerNorm, Linear, Module, Parameter, StateDict, init, join_prefix};
use tensa_tensor::{Device, PrimBackend, Tensor};

use crate::{
    config::{N_POS_FEAT, PredictorConfig},
    data::{FeatureStats, TrainingBatch, frame_positions},
    error::{ChotuError, Result},
};

/// SwiGLU feed-forward network (`w_down(silu(gate) * up)`).
#[derive(Debug, Clone)]
pub struct SwiGluFfn<B: PrimBackend> {
    /// Fused gate+up projection `[2 * hidden_dim, dim]`.
    pub w_gate_up: Linear<B>,
    /// Output projection `[dim, hidden_dim]`.
    pub w_down: Linear<B>,
}

impl<B: PrimBackend> SwiGluFfn<B> {
    /// Creates a new [`SwiGluFfn`] with `hidden_dim = dim * ffn_mult`.
    ///
    /// # Errors
    /// Propagates allocation errors.
    pub fn new(dev: &Device<B>, dim: usize, ffn_mult: usize) -> Result<Self> {
        let hidden = dim * ffn_mult;
        Ok(Self {
            w_gate_up: Linear::new(dev, dim, 2 * hidden, true)?,
            w_down: Linear::new(dev, hidden, dim, true)?,
        })
    }

    /// Forward pass `[B, L, dim] -> [B, L, dim]`.
    ///
    /// # Errors
    /// Propagates linear/activation errors.
    pub fn forward(&self, x: &Variable<B>) -> Result<Variable<B>> {
        let gu = self.w_gate_up.forward(x)?;
        let chunks = gu.chunk(2, -1)?;
        let h = chunks[0].silu()?.mul(&chunks[1])?;
        Ok(self.w_down.forward(&h)?)
    }
}

impl<B: PrimBackend> Module<B> for SwiGluFfn<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.w_gate_up
            .named_parameters(&join_prefix(prefix, "w_gate_up"), out);
        self.w_down
            .named_parameters(&join_prefix(prefix, "w_down"), out);
    }
}

fn apply_rope<B: PrimBackend>(
    x: &Variable<B>,
    cos: &Variable<B>,
    sin: &Variable<B>,
) -> Result<Variable<B>> {
    let half = *x.dims().last().unwrap_or(&0) / 2;
    let x1 = x.narrow(-1, 0, half)?;
    let x2 = x.narrow(-1, half, half)?;
    let out1 = x1.mul(cos)?.sub(&x2.mul(sin)?)?;
    let out2 = x1.mul(sin)?.add(&x2.mul(cos)?)?;
    Ok(Variable::cat(&[&out1, &out2], -1)?)
}

/// Exclusive Self-Attention projection: removes the self-value direction from attention output.
fn exclusive_self_attention_proj<B: PrimBackend>(
    y: &Variable<B>,
    v: &Variable<B>,
) -> Result<Variable<B>> {
    let v_norm = v.square()?.sum_dim(-1, true)?.add_scalar(1e-12)?.sqrt()?;
    let s = v_norm.add_scalar(1e-6)?;
    let s_sq = s.square()?;
    let dot = y.mul(v)?.sum_dim(-1, true)?;
    let proj = dot.div(&s_sq)?.mul(v)?;
    Ok(y.sub(&proj)?)
}

/// Weight-tied K-loop XSA-SWA Transformer block with pinned NoPE attention sinks.
#[derive(Debug, Clone)]
pub struct LoopedXsaSwaBlock<B: PrimBackend> {
    /// Model dimension.
    pub dim: usize,
    /// Attention head count.
    pub num_heads: usize,
    /// Per-head dimension (`dim / num_heads`, even).
    pub head_dim: usize,
    /// Number of weight-tied loops.
    pub num_loops: usize,
    /// Causal sliding window width.
    pub window: usize,
    /// Future lookahead width.
    pub lookahead: usize,
    /// Number of pinned attention sink tokens.
    pub num_sinks: usize,
    /// Attention scaling `1 / sqrt(head_dim)`.
    pub scale: f32,
    /// Per-loop embedding `[num_loops, 1, 1, dim]`.
    pub loop_emb: Parameter<B>,
    /// Pinned sink keys `[num_loops, 1, num_heads, num_sinks, head_dim]`.
    pub sink_k: Parameter<B>,
    /// Pinned sink values `[num_loops, 1, num_heads, num_sinks, head_dim]`.
    pub sink_v: Parameter<B>,
    /// Pre-attention LayerNorm.
    pub norm1: LayerNorm<B>,
    /// QKV projection `[3 * dim, dim]`.
    pub qkv: Linear<B>,
    /// Attention output projection `[dim, dim]`.
    pub out_proj: Linear<B>,
    /// Pre-FFN LayerNorm.
    pub norm2: LayerNorm<B>,
    /// SwiGLU FFN.
    pub ffn: SwiGluFfn<B>,
    inv_freq: Vec<f32>,
}

impl<B: PrimBackend> LoopedXsaSwaBlock<B> {
    /// Constructs a [`LoopedXsaSwaBlock`].
    ///
    /// # Errors
    /// Propagates allocation or validation errors.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        dev: &Device<B>,
        dim: usize,
        num_heads: usize,
        num_loops: usize,
        window: usize,
        lookahead: usize,
        num_sinks: usize,
        ffn_mult: usize,
    ) -> Result<Self> {
        let head_dim = dim / num_heads;
        let inv_freq: Vec<f32> = (0..head_dim)
            .step_by(2)
            .map(|i| 1.0_f32 / 10_000.0_f32.powf(i as f32 / head_dim as f32))
            .collect();
        Ok(Self {
            dim,
            num_heads,
            head_dim,
            num_loops,
            window,
            lookahead,
            num_sinks,
            scale: 1.0 / (head_dim as f32).sqrt(),
            loop_emb: Parameter::new(init::zeros(dev, [num_loops, 1, 1, dim])?),
            sink_k: Parameter::new(Tensor::randn_scaled(
                dev,
                [num_loops, 1, num_heads, num_sinks, head_dim],
                0.0,
                0.02,
            )?),
            sink_v: Parameter::new(Tensor::randn_scaled(
                dev,
                [num_loops, 1, num_heads, num_sinks, head_dim],
                0.0,
                0.02,
            )?),
            norm1: LayerNorm::new(dev, dim, 1e-5)?,
            qkv: Linear::new(dev, dim, 3 * dim, true)?,
            out_proj: Linear::new(dev, dim, dim, true)?,
            norm2: LayerNorm::new(dev, dim, 1e-5)?,
            ffn: SwiGluFfn::new(dev, dim, ffn_mult)?,
            inv_freq,
        })
    }

    fn rope_cos_sin(
        &self,
        dev: &Device<B>,
        seq_len: usize,
    ) -> Result<(Variable<B>, Variable<B>)> {
        let half = self.head_dim / 2;
        let mut cos_v = Vec::with_capacity(seq_len * half);
        let mut sin_v = Vec::with_capacity(seq_len * half);
        for p in 0..seq_len {
            for &inv in &self.inv_freq {
                let ang = (p as f32) * inv;
                cos_v.push(ang.cos());
                sin_v.push(ang.sin());
            }
        }
        let cos = Variable::constant(Tensor::from_slice_f32(dev, &cos_v, [1, 1, seq_len, half])?);
        let sin = Variable::constant(Tensor::from_slice_f32(dev, &sin_v, [1, 1, seq_len, half])?);
        Ok((cos, sin))
    }

    fn build_attn_bias(
        &self,
        dev: &Device<B>,
        bsz: usize,
        seq_len: usize,
        mask_host: Option<&[f32]>,
    ) -> Result<Variable<B>> {
        let kv_len = self.num_sinks + seq_len;
        let out_b = if mask_host.is_some() { bsz } else { 1 };
        let mut bias = vec![-1e9_f32; out_b * seq_len * kv_len];
        for bi in 0..out_b {
            for q in 0..seq_len {
                let row = (bi * seq_len + q) * kv_len;
                for s in 0..self.num_sinks {
                    bias[row + s] = 0.0;
                }
                let k_lo = q.saturating_sub(self.window.saturating_sub(1));
                let k_hi = (q + self.lookahead + 1).min(seq_len);
                for k in k_lo..k_hi {
                    let valid = mask_host.is_none_or(|m| m[bi * seq_len + k] > 0.5);
                    if valid {
                        bias[row + self.num_sinks + k] = 0.0;
                    }
                }
            }
        }
        Ok(Variable::constant(Tensor::from_slice_f32(
            dev,
            &bias,
            [out_b, 1, seq_len, kv_len],
        )?))
    }

    /// Forward pass `[B, L, dim] -> [B, L, dim]`.
    /// `film`: optional `[B, num_loops, 2, dim]`.
    /// `mask`: optional `[B, L]` validity mask (1.0 valid, 0.0 pad).
    ///
    /// # Errors
    /// Propagates tensor/autograd execution errors.
    pub fn forward(
        &self,
        x: &Variable<B>,
        mask: Option<&Variable<B>>,
        mask_host: Option<&[f32]>,
        film: Option<&Variable<B>>,
    ) -> Result<Variable<B>> {
        let dims = x.dims();
        let (bsz, seq_len) = (dims[0], dims[1]);
        let dev = x.device();
        let (cos, sin) = self.rope_cos_sin(dev, seq_len)?;
        let attn_bias = self.build_attn_bias(dev, bsz, seq_len, mask_host)?;
        let mask_3d = match mask {
            Some(m) => Some(m.unsqueeze(-1)?),
            None => None,
        };

        let loop_emb_v = self.loop_emb.var();
        let sink_k_v = self.sink_k.var();
        let sink_v_v = self.sink_v.var();

        let mut h = x.clone();
        for loop_idx in 0..self.num_loops {
            let le = loop_emb_v
                .narrow(0, loop_idx, 1)?
                .reshape([1, 1, self.dim])?;
            let mut h_in = self.norm1.forward(&h.add(&le)?)?;
            if let Some(f) = film {
                let sc = f
                    .narrow(1, loop_idx, 1)?
                    .narrow(2, 0, 1)?
                    .reshape([bsz, 1, self.dim])?;
                let sh = f
                    .narrow(1, loop_idx, 1)?
                    .narrow(2, 1, 1)?
                    .reshape([bsz, 1, self.dim])?;
                h_in = h_in.mul(&sc.add_scalar(1.0)?)?.add(&sh)?;
            }

            let qkv = self
                .qkv
                .forward(&h_in)?
                .reshape([bsz, seq_len, 3, self.num_heads, self.head_dim])?;
            let q = qkv
                .narrow(2, 0, 1)?
                .reshape([bsz, seq_len, self.num_heads, self.head_dim])?
                .transpose(1, 2)?;
            let k = qkv
                .narrow(2, 1, 1)?
                .reshape([bsz, seq_len, self.num_heads, self.head_dim])?
                .transpose(1, 2)?;
            let v = qkv
                .narrow(2, 2, 1)?
                .reshape([bsz, seq_len, self.num_heads, self.head_dim])?
                .transpose(1, 2)?;

            let q = apply_rope(&q, &cos, &sin)?;
            let k = apply_rope(&k, &cos, &sin)?;

            let sk = sink_k_v
                .narrow(0, loop_idx, 1)?
                .reshape([1, self.num_heads, self.num_sinks, self.head_dim])?
                .broadcast_to(&[bsz, self.num_heads, self.num_sinks, self.head_dim])?;
            let sv = sink_v_v
                .narrow(0, loop_idx, 1)?
                .reshape([1, self.num_heads, self.num_sinks, self.head_dim])?
                .broadcast_to(&[bsz, self.num_heads, self.num_sinks, self.head_dim])?;

            let k_full = Variable::cat(&[&sk, &k], 2)?;
            let v_full = Variable::cat(&[&sv, &v], 2)?;

            let scores = q
                .matmul_transposed(&k_full, false, true)?
                .mul_scalar(self.scale)?
                .add(&attn_bias)?;
            let attn = scores.softmax(-1)?;
            let y = attn.matmul(&v_full)?;
            let z = exclusive_self_attention_proj(&y, &v)?
                .transpose(1, 2)?
                .contiguous()?
                .reshape([bsz, seq_len, self.dim])?;

            h = h.add(&self.out_proj.forward(&z)?)?;
            h = h.add(&self.ffn.forward(&self.norm2.forward(&h)?)?)?;
            if let Some(ref m3) = mask_3d {
                h = h.mul(m3)?;
            }
        }
        Ok(h)
    }
}

impl<B: PrimBackend> Module<B> for LoopedXsaSwaBlock<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        out.insert(join_prefix(prefix, "loop_emb"), self.loop_emb.clone());
        out.insert(join_prefix(prefix, "sink_k"), self.sink_k.clone());
        out.insert(join_prefix(prefix, "sink_v"), self.sink_v.clone());
        self.norm1
            .named_parameters(&join_prefix(prefix, "norm1"), out);
        self.qkv.named_parameters(&join_prefix(prefix, "qkv"), out);
        self.out_proj
            .named_parameters(&join_prefix(prefix, "out_proj"), out);
        self.norm2
            .named_parameters(&join_prefix(prefix, "norm2"), out);
        self.ffn.named_parameters(&join_prefix(prefix, "ffn"), out);
    }
}

/// Frame-level outputs produced by [`ChotuV03Predictor`].
#[derive(Debug)]
pub struct PredictorOutput<B: PrimBackend> {
    /// Predicted log durations `[B, P]`.
    pub log_dur: Variable<B>,
    /// Predicted log-F0 `[B, T]`.
    pub lf0: Variable<B>,
    /// Pre-sigmoid voicing logits `[B, T]` (used directly for BCE-with-logits).
    pub voi_logits: Variable<B>,
    /// Sigmoid voicing probability `[B, T]`.
    pub voi: Variable<B>,
    /// Predicted MCEP `[B, T, n_mcep]`.
    pub mcep: Variable<B>,
    /// Predicted BAP `[B, T, n_bap]`.
    pub bap: Variable<B>,
    /// Predicted acoustic latent `[B, T, n_latent]`.
    pub latent: Variable<B>,
    /// Predicted energy `[B, T]`.
    pub energy: Variable<B>,
    /// Optional predicted 100-bin Vocos-24k Log-Mel `[B, T, n_mel]` (`Some` when `cfg.n_mel > 0`).
    pub mel100: Option<Variable<B>>,
    /// Decoder speaker conditioning vector `[B, dec_spk_dim]`.
    pub dec_spk: Variable<B>,
}

/// Chotu-TTS v0.3 / Pro 80 Hz predictor.
#[derive(Debug)]
pub struct ChotuV03Predictor<B: PrimBackend> {
    /// Model configuration.
    pub cfg: PredictorConfig,
    /// Phoneme embedding table `[vocab_size, enc_dim]`.
    pub emb: Embedding<B>,
    /// Speaker voice table `[num_speakers, voice_dim]`.
    pub voice_table: Parameter<B>,
    /// 4-loop phoneme encoder.
    pub encoder: LoopedXsaSwaBlock<B>,
    /// Duration MLP layer 0 (`enc_dim -> 32`).
    pub dur_head_0: Linear<B>,
    /// Duration MLP layer 2 (`32 -> 1`).
    pub dur_head_2: Linear<B>,
    /// Decoder input projection (`enc_dim + 6 -> dec_dim`).
    pub dec_in: Linear<B>,
    /// Decoder speaker projection (`dec_spk_dim -> dec_dim`).
    pub dec_spk_proj: Linear<B>,
    /// Decoder FiLM layer 0 (`dec_spk_dim -> film_hidden`).
    pub dec_film_0: Linear<B>,
    /// Decoder FiLM layer 2 (`film_hidden -> dec_loops * 2 * dec_dim`).
    pub dec_film_2: Linear<B>,
    /// 4-loop 80 Hz acoustic decoder.
    pub decoder: LoopedXsaSwaBlock<B>,
    /// Output projection (`dec_dim -> out_dim`).
    pub out_head: Linear<B>,
    /// Optional 100-bin Vocos-24k Log-Mel projection (`dec_dim -> n_mel`).
    pub mel_head: Option<Linear<B>>,
    lf0_mean: Arc<Mutex<Tensor<B>>>,
    lf0_std: Arc<Mutex<Tensor<B>>>,
    mcep_mean: Arc<Mutex<Tensor<B>>>,
    mcep_std: Arc<Mutex<Tensor<B>>>,
}

impl<B: PrimBackend> ChotuV03Predictor<B> {
    /// Constructs a new [`ChotuV03Predictor`] from `cfg`.
    ///
    /// # Errors
    /// Propagates validation or device allocation errors.
    pub fn new(dev: &Device<B>, cfg: PredictorConfig) -> Result<Self> {
        cfg.validate()?;
        let dec_spk_dim = cfg.dec_spk_dim();
        Ok(Self {
            emb: Embedding::new(dev, cfg.vocab_size, cfg.enc_dim)?,
            voice_table: Parameter::new(Tensor::randn_scaled(
                dev,
                [cfg.num_speakers, cfg.voice_dim],
                0.0,
                0.05,
            )?),
            encoder: LoopedXsaSwaBlock::new(
                dev,
                cfg.enc_dim,
                cfg.enc_heads,
                cfg.enc_loops,
                cfg.enc_window,
                cfg.enc_lookahead,
                cfg.enc_sinks,
                2,
            )?,
            dur_head_0: Linear::new(dev, cfg.enc_dim, 32, true)?,
            dur_head_2: Linear::new(dev, 32, 1, true)?,
            dec_in: Linear::new(dev, cfg.enc_dim + N_POS_FEAT, cfg.dec_dim, true)?,
            dec_spk_proj: Linear::new(dev, dec_spk_dim, cfg.dec_dim, true)?,
            dec_film_0: Linear::new(dev, dec_spk_dim, cfg.film_hidden, true)?,
            dec_film_2: Linear::new(
                dev,
                cfg.film_hidden,
                cfg.dec_loops * 2 * cfg.dec_dim,
                true,
            )?,
            decoder: LoopedXsaSwaBlock::new(
                dev,
                cfg.dec_dim,
                cfg.dec_heads,
                cfg.dec_loops,
                cfg.dec_window,
                cfg.dec_lookahead,
                cfg.dec_sinks,
                2,
            )?,
            out_head: Linear::new(dev, cfg.dec_dim, cfg.out_dim(), true)?,
            mel_head: if cfg.n_mel > 0 {
                Some(Linear::new(dev, cfg.dec_dim, cfg.n_mel, true)?)
            } else {
                None
            },
            lf0_mean: Arc::new(Mutex::new(Tensor::from_slice_f32(dev, &[5.0], [1])?)),
            lf0_std: Arc::new(Mutex::new(Tensor::from_slice_f32(dev, &[0.35], [1])?)),
            mcep_mean: Arc::new(Mutex::new(init::zeros(dev, [cfg.n_mcep])?)),
            mcep_std: Arc::new(Mutex::new(init::ones(dev, [cfg.n_mcep])?)),
            cfg,
        })
    }

    /// Sets dataset-derived feature normalization buffers (`lf0_mean/std`, `mcep_mean/std`).
    ///
    /// # Errors
    /// Propagates device upload errors.
    pub fn set_feature_stats(&self, dev: &Device<B>, stats: &FeatureStats) -> Result<()> {
        if stats.mcep_mean.len() != self.cfg.n_mcep || stats.mcep_std.len() != self.cfg.n_mcep {
            return Err(ChotuError::Invalid(format!(
                "mcep stats len mismatch: expected {}",
                self.cfg.n_mcep
            )));
        }
        *self
            .lf0_mean
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) =
            Tensor::from_slice_f32(dev, &[stats.lf0_mean], [1])?;
        *self
            .lf0_std
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) =
            Tensor::from_slice_f32(dev, &[stats.lf0_std], [1])?;
        *self
            .mcep_mean
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) =
            Tensor::from_slice_f32(dev, &stats.mcep_mean, [self.cfg.n_mcep])?;
        *self
            .mcep_std
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) =
            Tensor::from_slice_f32(dev, &stats.mcep_std, [self.cfg.n_mcep])?;
        Ok(())
    }

    /// Returns the current `mcep_std` buffer `[n_mcep]`.
    #[must_use]
    pub fn mcep_std_tensor(&self) -> Tensor<B> {
        self.mcep_std
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Applies Chotu 3-stage parameter freezing policy.
    /// - Stage 1: duration path (`emb`, `voice_table`, `encoder`, `dur_head_*`).
    /// - Stage 2: acoustic decoder path (`dec_in`, `dec_spk_proj`, `dec_film_*`, `decoder`, `out_head`).
    /// - Stage 3: entire predictor unfrozen.
    /// - Stage 0: entire predictor frozen (vocoder oracle training).
    pub fn set_stage_trainable(&self, stage: u8) {
        let mut params = BTreeMap::new();
        self.named_parameters("", &mut params);
        for (name, p) in params {
            let req = match stage {
                0 => false,
                1 => {
                    name.starts_with("emb.")
                        || name == "voice_table"
                        || name.starts_with("encoder.")
                        || name.starts_with("dur_head.")
                }
                2 => {
                    name.starts_with("dec_in.")
                        || name.starts_with("dec_spk_proj.")
                        || name.starts_with("dec_film.")
                        || name.starts_with("decoder.")
                        || name.starts_with("out_head.")
                        || name.starts_with("mel_head.")
                }
                _ => true,
            };
            p.set_requires_grad(req);
        }
    }

    /// Extracts encoder speaker slice `[B, enc_dim]`.
    ///
    /// # Errors
    /// Propagates index_select/narrow errors.
    pub fn get_enc_spk(&self, spk: &Tensor<B>) -> Result<Variable<B>> {
        let rows = self.voice_table.var().index_select(0, spk)?;
        Ok(rows.narrow(1, 0, self.cfg.enc_dim)?)
    }

    /// Extracts decoder speaker slice `[B, dec_spk_dim]`.
    ///
    /// # Errors
    /// Propagates index_select/narrow errors.
    pub fn get_dec_spk(&self, spk: &Tensor<B>) -> Result<Variable<B>> {
        let rows = self.voice_table.var().index_select(0, spk)?;
        Ok(rows.narrow(1, self.cfg.enc_dim, self.cfg.dec_spk_dim())?)
    }

    /// Runs the phoneme encoder and duration head, returning `(enc [B, P, enc_dim], log_dur [B, P])`.
    ///
    /// # Errors
    /// Propagates tensor/autograd errors.
    pub fn encode_phonemes(
        &self,
        ids: &Tensor<B>,
        spk: &Tensor<B>,
        p_mask: Option<&Variable<B>>,
        p_mask_host: Option<&[f32]>,
    ) -> Result<(Variable<B>, Variable<B>)> {
        let enc_spk = self.get_enc_spk(spk)?.unsqueeze(1)?;
        let mut x = self.emb.forward(ids)?.add(&enc_spk)?;
        if let Some(m) = p_mask {
            x = x.mul(&m.unsqueeze(-1)?)?;
        }
        let enc = self.encoder.forward(&x, p_mask, p_mask_host, None)?;
        let d_h = self.dur_head_0.forward(&enc)?.silu()?;
        let log_dur = self.dur_head_2.forward(&d_h)?.squeeze(Some(-1))?;
        Ok((enc, log_dur))
    }

    /// Runs the 80 Hz frame decoder on expanded encoder features and positional features.
    ///
    /// # Errors
    /// Propagates tensor/autograd errors.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_frames(
        &self,
        exp_enc: &Variable<B>,
        pos: &Variable<B>,
        dec_spk: &Variable<B>,
        f_mask: Option<&Variable<B>>,
        f_mask_host: Option<&[f32]>,
    ) -> Result<PredictorOutput<B>> {
        let bsz = exp_enc.dims()[0];
        let cat = Variable::cat(&[exp_enc, pos], -1)?;
        let mut h = self
            .dec_in
            .forward(&cat)?
            .add(&self.dec_spk_proj.forward(dec_spk)?.unsqueeze(1)?)?;
        if let Some(m) = f_mask {
            h = h.mul(&m.unsqueeze(-1)?)?;
        }
        let film_h = self.dec_film_0.forward(dec_spk)?.silu()?;
        let film = self.dec_film_2.forward(&film_h)?.reshape([
            bsz,
            self.cfg.dec_loops,
            2,
            self.cfg.dec_dim,
        ])?;
        let dec = self.decoder.forward(&h, f_mask, f_mask_host, Some(&film))?;
        let out = self.out_head.forward(&dec)?;
        let mel100 = match &self.mel_head {
            Some(mh) => Some(mh.forward(&dec)?),
            None => None,
        };
        self.split_outputs(
            &out,
            mel100,
            Variable::constant(Tensor::from_slice_f32(exp_enc.device(), &[0.0], [1])?),
            dec_spk.clone(),
        )
    }

    fn split_outputs(
        &self,
        out: &Variable<B>,
        mel100: Option<Variable<B>>,
        log_dur: Variable<B>,
        dec_spk: Variable<B>,
    ) -> Result<PredictorOutput<B>> {
        let lf0_mean = Variable::constant(
            self.lf0_mean
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone(),
        );
        let lf0_std = Variable::constant(
            self.lf0_std
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone(),
        );
        let mcep_mean = Variable::constant(
            self.mcep_mean
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone(),
        );
        let mcep_std = Variable::constant(
            self.mcep_std
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone(),
        );

        let lf0 = out
            .narrow(-1, 0, 1)?
            .squeeze(Some(-1))?
            .mul(&lf0_std)?
            .add(&lf0_mean)?
            .clamp(3.85, 6.2)?;
        let voi_logits = out.narrow(-1, 1, 1)?.squeeze(Some(-1))?;
        let voi = voi_logits.sigmoid()?;
        let mcep = out
            .narrow(-1, 2, self.cfg.n_mcep)?
            .mul(&mcep_std)?
            .add(&mcep_mean)?;
        let bap = out
            .narrow(-1, 2 + self.cfg.n_mcep, self.cfg.n_bap)?
            .sigmoid()?
            .affine(0.97, 0.03)?;
        let lat_s = 2 + self.cfg.n_mcep + self.cfg.n_bap;
        let latent = out.narrow(-1, lat_s, self.cfg.n_latent)?;
        let energy = out
            .narrow(-1, lat_s + self.cfg.n_latent, 1)?
            .squeeze(Some(-1))?;

        Ok(PredictorOutput {
            log_dur,
            lf0,
            voi_logits,
            voi,
            mcep,
            bap,
            latent,
            energy,
            mel100,
            dec_spk,
        })
    }

    /// Full training forward pass over a [`TrainingBatch`].
    ///
    /// # Errors
    /// Propagates tensor/autograd errors.
    pub fn forward_batch(&self, batch: &TrainingBatch<B>) -> Result<PredictorOutput<B>> {
        let p_mask_host = batch.p_mask.to_vec_f32()?;
        let p_mask_v = Variable::constant(batch.p_mask.clone());
        let (enc, log_dur) = self.encode_phonemes(
            &batch.ids,
            &batch.spk,
            Some(&p_mask_v),
            Some(&p_mask_host),
        )?;
        let enc_flat = enc.reshape([batch.batch_size * batch.max_p, self.cfg.enc_dim])?;
        let exp_enc = enc_flat
            .index_select(0, &batch.p2f_flat)?
            .reshape([batch.batch_size, batch.t_use, self.cfg.enc_dim])?;
        let dec_spk = self.get_dec_spk(&batch.spk)?;
        let pos_v = Variable::constant(batch.pos.clone());
        let f_mask_host = batch.f_mask.to_vec_f32()?;
        let f_mask_v = Variable::constant(batch.f_mask.clone());
        let mut out = self.decode_frames(
            &exp_enc,
            &pos_v,
            &dec_spk,
            Some(&f_mask_v),
            Some(&f_mask_host),
        )?;
        out.log_dur = log_dur;
        Ok(out)
    }

    /// Single-utterance end-to-end inference (predicts integer durations, expands, and decodes).
    ///
    /// # Errors
    /// Propagates tensor/autograd errors.
    pub fn infer_single(
        &self,
        dev: &Device<B>,
        phoneme_ids: &[u32],
        spk_id: u32,
    ) -> Result<(Vec<u32>, PredictorOutput<B>)> {
        let p_len = phoneme_ids.len();
        let ids_i32: Vec<i32> = phoneme_ids.iter().map(|&x| x as i32).collect();
        let ids_t = Tensor::from_slice_i32(dev, &ids_i32, [1, p_len])?;
        let spk_t = Tensor::from_slice_i32(dev, &[spk_id as i32], [1])?;
        let (enc, log_dur) = self.encode_phonemes(&ids_t, &spk_t, None, None)?;
        let ld_vec = log_dur.data().to_vec_f32()?;
        let durs: Vec<u32> = ld_vec
            .iter()
            .map(|&v| v.clamp(0.0, 4.5).exp().round().max(1.0) as u32)
            .collect();
        let total_frames: usize = durs.iter().map(|&d| d as usize).sum();
        let (phon_idx, pos_v) = frame_positions(&durs, 0, total_frames);
        let p2f_t = Tensor::from_slice_i32(dev, &phon_idx, [total_frames])?;
        let exp_enc = enc
            .reshape([p_len, self.cfg.enc_dim])?
            .index_select(0, &p2f_t)?
            .reshape([1, total_frames, self.cfg.enc_dim])?;
        let pos_t = Variable::constant(Tensor::from_slice_f32(
            dev,
            &pos_v,
            [1, total_frames, N_POS_FEAT],
        )?);
        let dec_spk = self.get_dec_spk(&spk_t)?;
        let mut out = self.decode_frames(&exp_enc, &pos_t, &dec_spk, None, None)?;
        out.log_dur = log_dur;
        Ok((durs, out))
    }
}

impl<B: PrimBackend> Module<B> for ChotuV03Predictor<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.emb.named_parameters(&join_prefix(prefix, "emb"), out);
        out.insert(
            join_prefix(prefix, "voice_table"),
            self.voice_table.clone(),
        );
        self.encoder
            .named_parameters(&join_prefix(prefix, "encoder"), out);
        self.dur_head_0
            .named_parameters(&join_prefix(prefix, "dur_head.0"), out);
        self.dur_head_2
            .named_parameters(&join_prefix(prefix, "dur_head.2"), out);
        self.dec_in
            .named_parameters(&join_prefix(prefix, "dec_in"), out);
        self.dec_spk_proj
            .named_parameters(&join_prefix(prefix, "dec_spk_proj"), out);
        self.dec_film_0
            .named_parameters(&join_prefix(prefix, "dec_film.0"), out);
        self.dec_film_2
            .named_parameters(&join_prefix(prefix, "dec_film.2"), out);
        self.decoder
            .named_parameters(&join_prefix(prefix, "decoder"), out);
        self.out_head
            .named_parameters(&join_prefix(prefix, "out_head"), out);
        if let Some(ref mh) = self.mel_head {
            mh.named_parameters(&join_prefix(prefix, "mel_head"), out);
        }
    }

    fn named_buffers(&self, prefix: &str, out: &mut BTreeMap<String, Tensor<B>>) {
        out.insert(
            join_prefix(prefix, "lf0_mean"),
            self.lf0_mean
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone(),
        );
        out.insert(
            join_prefix(prefix, "lf0_std"),
            self.lf0_std
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone(),
        );
        out.insert(
            join_prefix(prefix, "mcep_mean"),
            self.mcep_mean
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone(),
        );
        out.insert(
            join_prefix(prefix, "mcep_std"),
            self.mcep_std
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone(),
        );
    }

    fn load_buffers(&self, prefix: &str, state: &StateDict<B>) -> tensa_nn::Result<()> {
        for (key, dst) in [
            ("lf0_mean", &self.lf0_mean),
            ("lf0_std", &self.lf0_std),
            ("mcep_mean", &self.mcep_mean),
            ("mcep_std", &self.mcep_std),
        ] {
            let full = join_prefix(prefix, key);
            if let Some(t) = state.get(&full) {
                *dst.lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = t.clone();
            }
        }
        Ok(())
    }
}

//! Strictly upstream-compatible `Chotu-TTS v0.3` predictor (`LoopedXSASWABlock`, 80 Hz native).
//!
//! Matches every parameter name, shape, and numerical operation of
//! `KingNish24/chotu-tts` `src/chotu_tts/models/v03/predictor.py` (`50` tensors under prefix
//! `pred.`), supporting 1:1 warm-start from official `chotu_tts_v0_3.pt` (including speaker table
//! expansion for multilingual voices).
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods, clippy::too_many_arguments)]

use std::collections::BTreeMap;

use tensa_audio_train::{AudioTrainError, Result, read_f32_tensor};
use tensa_autograd::Variable;
use tensa_core::DType;
use tensa_nn::{Embedding, LayerNorm, Linear, Module, Parameter, init, join_prefix};
use tensa_tensor::{Device, PrimBackend, Tensor};

use crate::config::{N_POS_FEAT, PredictorConfig};

/// Half-split Rotary Position Embedding matching upstream `apply_rope`.
fn apply_rope<B: PrimBackend>(
    x: &Variable<B>,
    cos: &Variable<B>,
    sin: &Variable<B>,
) -> Result<Variable<B>> {
    let d = *x.dims().last().unwrap_or(&0);
    let half = d / 2;
    let x1 = x.narrow(-1, 0, half)?;
    let x2 = x.narrow(-1, half, half)?;
    let r1 = x1.mul(cos)?.sub(&x2.mul(sin)?)?;
    let r2 = x1.mul(sin)?.add(&x2.mul(cos)?)?;
    Ok(Variable::cat(&[&r1, &r2], -1)?)
}

/// Exclusive Self-Attention projection: removes the self-value direction from attention output.
fn exclusive_self_attention_proj<B: PrimBackend>(
    y: &Variable<B>,
    v: &Variable<B>,
) -> Result<Variable<B>> {
    let v_norm = v
        .square()?
        .sum_dim(-1, true)?
        .add_scalar(1e-12)?
        .sqrt()?
        .add_scalar(1e-6)?;
    let denom = v_norm.square()?;
    let dot = y.mul(v)?.sum_dim(-1, true)?;
    let proj = dot.div(&denom)?.mul(v)?;
    Ok(y.sub(&proj)?)
}

/// SwiGLU feed-forward block matching upstream `SwiGLUFFN`.
#[derive(Debug, Clone)]
pub struct SwiGluFfn<B: PrimBackend> {
    /// Fused gate+up projection `[2 * hidden, dim]`.
    pub w_gate_up: Linear<B>,
    /// Down projection `[dim, hidden]`.
    pub w_down: Linear<B>,
}

impl<B: PrimBackend> SwiGluFfn<B> {
    /// Creates a new [`SwiGluFfn`].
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

    /// Forward pass `[B, S, dim] -> [B, S, dim]`.
    ///
    /// # Errors
    /// Propagates execution errors.
    pub fn forward(&self, x: &Variable<B>) -> Result<Variable<B>> {
        let gu = self.w_gate_up.forward(x)?;
        let parts = gu.chunk(2, -1)?;
        let h = parts[0].silu()?.mul(&parts[1])?;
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

/// Weight-tied K-loop XSA-SWA block with pinned NoPE sink slots matching upstream
/// `LoopedXSASWABlock`.
#[derive(Debug, Clone)]
pub struct LoopedXsaSwaBlock<B: PrimBackend> {
    /// Hidden width.
    pub dim: usize,
    /// Attention head count.
    pub num_heads: usize,
    /// Per-head width (`dim / num_heads`).
    pub head_dim: usize,
    /// Number of weight-tied loops (`4`).
    pub num_loops: usize,
    /// Causal history window length.
    pub window: usize,
    /// Future lookahead tokens/frames.
    pub lookahead: usize,
    /// Number of pinned NoPE sink slots (`2`).
    pub num_sinks: usize,
    scale: f32,
    inv_freq: Vec<f32>,
    /// Per-loop additive embedding `[num_loops, 1, 1, dim]`.
    pub loop_emb: Parameter<B>,
    /// Pinned NoPE sink keys `[num_loops, 1, num_heads, num_sinks, head_dim]`.
    pub sink_k: Parameter<B>,
    /// Pinned NoPE sink values `[num_loops, 1, num_heads, num_sinks, head_dim]`.
    pub sink_v: Parameter<B>,
    /// Pre-attention LayerNorm.
    pub norm1: LayerNorm<B>,
    /// Fused QKV linear `[3 * dim, dim]`.
    pub qkv: Linear<B>,
    /// Attention output projection `[dim, dim]`.
    pub out_proj: Linear<B>,
    /// Pre-FFN LayerNorm.
    pub norm2: LayerNorm<B>,
    /// SwiGLU feed-forward network.
    pub ffn: SwiGluFfn<B>,
}

impl<B: PrimBackend> LoopedXsaSwaBlock<B> {
    /// Creates a new [`LoopedXsaSwaBlock`].
    ///
    /// # Errors
    /// Propagates allocation or invalid-dimension errors.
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
        if dim == 0 || num_heads == 0 || !dim.is_multiple_of(num_heads) {
            return Err(AudioTrainError::InvalidArg(format!(
                "LoopedXsaSwaBlock dim {dim} must be divisible by num_heads {num_heads}"
            )));
        }
        let head_dim = dim / num_heads;
        if !head_dim.is_multiple_of(2) {
            return Err(AudioTrainError::InvalidArg(format!(
                "LoopedXsaSwaBlock head_dim {head_dim} must be even"
            )));
        }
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
            inv_freq,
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
        })
    }

    fn rope_cos_sin(&self, dev: &Device<B>, seq_len: usize) -> Result<(Variable<B>, Variable<B>)> {
        let half = self.inv_freq.len();
        let mut cos_v = Vec::with_capacity(seq_len * half);
        let mut sin_v = Vec::with_capacity(seq_len * half);
        for p in 0..seq_len {
            let pf = p as f32;
            for &inv_f in &self.inv_freq {
                let ang = pf * inv_f;
                cos_v.push(ang.cos());
                sin_v.push(ang.sin());
            }
        }
        let cos_t = Tensor::from_slice_f32(dev, &cos_v, [1, 1, seq_len, half])?;
        let sin_t = Tensor::from_slice_f32(dev, &sin_v, [1, 1, seq_len, half])?;
        Ok((Variable::constant(cos_t), Variable::constant(sin_t)))
    }

    fn build_attn_bias(
        &self,
        dev: &Device<B>,
        bsz: usize,
        seq_len: usize,
        mask_host: Option<&[f32]>,
    ) -> Result<Variable<B>> {
        let k_total = self.num_sinks + seq_len;
        let b_out = if mask_host.is_some() { bsz } else { 1 };
        let mut bias = vec![-1e9_f32; b_out * seq_len * k_total];
        let win = self.window as isize;
        let la = self.lookahead as isize;
        for b in 0..b_out {
            let m_row = mask_host.map(|m| &m[b * seq_len..(b + 1) * seq_len]);
            for q in 0..seq_len {
                let row_off = (b * seq_len + q) * k_total;
                for s in 0..self.num_sinks {
                    bias[row_off + s] = 0.0;
                }
                let q_i = q as isize;
                let k_lo = (q_i - win + 1).max(0) as usize;
                let k_hi = ((q_i + la).min(seq_len as isize - 1) + 1).max(0) as usize;
                for k in k_lo..k_hi {
                    let valid = m_row.is_none_or(|m| m[k] > 0.5);
                    if valid {
                        bias[row_off + self.num_sinks + k] = 0.0;
                    }
                }
            }
        }
        let t = Tensor::from_slice_f32(dev, &bias, [b_out, 1, seq_len, k_total])?;
        Ok(Variable::constant(t))
    }

    /// Forward pass `[B, S, dim] -> [B, S, dim]`.
    ///
    /// `mask_host` is an optional flattened `[B * S]` float mask (`1.0` valid, `0.0` pad) paired
    /// with its device tensor `mask_dev` (`[B, S]`).
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn forward(
        &self,
        x: &Variable<B>,
        mask_dev: Option<&Tensor<B>>,
        mask_host: Option<&[f32]>,
        film: Option<&Variable<B>>,
    ) -> Result<Variable<B>> {
        let dims = x.dims();
        let (bsz, seq_len) = (dims[0], dims[1]);
        let dev = x.device();
        let (cos, sin) = self.rope_cos_sin(dev, seq_len)?;
        let attn_bias = self.build_attn_bias(dev, bsz, seq_len, mask_host)?;
        let mask_3d = match mask_dev {
            Some(m) => Some(Variable::constant(m.unsqueeze(-1)?)),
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

            let qkv = self.qkv.forward(&h_in)?.reshape([
                bsz,
                seq_len,
                3,
                self.num_heads,
                self.head_dim,
            ])?;
            let q_raw = qkv
                .narrow(2, 0, 1)?
                .squeeze(Some(2))?
                .transpose(1, 2)?
                .contiguous()?;
            let k_raw = qkv
                .narrow(2, 1, 1)?
                .squeeze(Some(2))?
                .transpose(1, 2)?
                .contiguous()?;
            let v = qkv
                .narrow(2, 2, 1)?
                .squeeze(Some(2))?
                .transpose(1, 2)?
                .contiguous()?;

            let q = apply_rope(&q_raw, &cos, &sin)?;
            let k = apply_rope(&k_raw, &cos, &sin)?;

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
                .matmul(&k_full.transpose(-2, -1)?)?
                .mul_scalar(self.scale)?;
            let attn = scores.add(&attn_bias)?.softmax(-1)?;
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

/// Acoustic outputs produced by [`ChotuV03Predictor`].
#[derive(Debug, Clone)]
pub struct PredictorOutput<B: PrimBackend> {
    /// Predicted log-duration per phoneme `[B, P]`.
    pub log_dur: Variable<B>,
    /// Predicted clamped log-F0 `[B, T]` in `[3.85, 6.2]`.
    pub lf0: Variable<B>,
    /// Raw voicing logits `[B, T]` before sigmoid (exact BCE loss input).
    pub voi_logits: Variable<B>,
    /// Predicted voicing probabilities `[B, T]` in `(0, 1)`.
    pub voi: Variable<B>,
    /// Denormalized 48-dim mel-cepstrum `[B, T, 48]`.
    pub mcep: Variable<B>,
    /// Predicted 5-band aperiodicity `[B, T, 5]` in `(0.03, 1.0)`.
    pub bap: Variable<B>,
    /// Predicted 32-dim neural vocoder latent `[B, T, 32]`.
    pub latent: Variable<B>,
    /// Predicted frame log-RMS energy `[B, T]`.
    pub energy: Variable<B>,
    /// Decoder speaker embedding slice `[B, 128]`.
    pub dec_spk: Variable<B>,
}

/// Strictly upstream-compatible `Chotu-TTS v0.3` 80 Hz acoustic predictor.
#[derive(Debug, Clone)]
pub struct ChotuV03Predictor<B: PrimBackend> {
    /// Predictor architecture config.
    pub cfg: PredictorConfig,
    /// Speaker voice table `[num_speakers, 224]` (`[..96]` encoder, `[96..]` decoder).
    pub voice_table: Parameter<B>,
    /// Phoneme embedding table `[vocab_size, 96]`.
    pub emb: Embedding<B>,
    /// 4-loop phoneme encoder.
    pub encoder: LoopedXsaSwaBlock<B>,
    /// Duration MLP layer 0 (`96 -> 32`).
    pub dur_head_0: Linear<B>,
    /// Duration MLP layer 2 (`32 -> 1`).
    pub dur_head_2: Linear<B>,
    /// Decoder input projection (`96 + 6 -> 160`).
    pub dec_in: Linear<B>,
    /// Decoder speaker projection (`128 -> 160`).
    pub dec_spk_proj: Linear<B>,
    /// Decoder FiLM MLP layer 0 (`128 -> 16`).
    pub dec_film_0: Linear<B>,
    /// Decoder FiLM MLP layer 2 (`16 -> 4 * 2 * 160`).
    pub dec_film_2: Linear<B>,
    /// 4-loop frame decoder.
    pub decoder: LoopedXsaSwaBlock<B>,
    /// Output acoustic head (`160 -> 88`).
    pub out_head: Linear<B>,
    /// Non-trainable dataset log-F0 mean scalar `[1]`.
    pub lf0_mean: Parameter<B>,
    /// Non-trainable dataset log-F0 std scalar `[1]`.
    pub lf0_std: Parameter<B>,
    /// Non-trainable dataset MCEP mean `[48]`.
    pub mcep_mean: Parameter<B>,
    /// Non-trainable dataset MCEP std `[48]`.
    pub mcep_std: Parameter<B>,
}

impl<B: PrimBackend> ChotuV03Predictor<B> {
    /// Creates a freshly initialized [`ChotuV03Predictor`].
    ///
    /// # Errors
    /// Propagates allocation/config errors.
    pub fn new(dev: &Device<B>, cfg: PredictorConfig) -> Result<Self> {
        let dec_spk_dim = cfg.dec_spk_dim();
        let out_dim = cfg.out_dim();
        Ok(Self {
            voice_table: Parameter::new(Tensor::randn_scaled(
                dev,
                [cfg.num_speakers, cfg.voice_dim],
                0.0,
                0.02,
            )?),
            emb: Embedding::new(dev, cfg.vocab_size, cfg.enc_dim)?,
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
            dec_film_2: Linear::new(dev, cfg.film_hidden, cfg.dec_loops * 2 * cfg.dec_dim, true)?,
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
            out_head: Linear::new(dev, cfg.dec_dim, out_dim, true)?,
            lf0_mean: Parameter::with_requires_grad(
                Tensor::from_slice_f32(dev, &[5.0], [1])?,
                false,
            ),
            lf0_std: Parameter::with_requires_grad(
                Tensor::from_slice_f32(dev, &[0.35], [1])?,
                false,
            ),
            mcep_mean: Parameter::with_requires_grad(init::zeros(dev, [cfg.n_mcep])?, false),
            mcep_std: Parameter::with_requires_grad(init::ones(dev, [cfg.n_mcep])?, false),
            cfg,
        })
    }

    /// Collects all 50 upstream-matching state tensors (46 trainable + 4 stats buffers) under
    /// `prefix` (typically `"pred"`).
    pub fn state_tensors(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        out.insert(join_prefix(prefix, "voice_table"), self.voice_table.clone());
        out.insert(join_prefix(prefix, "lf0_mean"), self.lf0_mean.clone());
        out.insert(join_prefix(prefix, "lf0_std"), self.lf0_std.clone());
        out.insert(join_prefix(prefix, "mcep_mean"), self.mcep_mean.clone());
        out.insert(join_prefix(prefix, "mcep_std"), self.mcep_std.clone());
        self.emb.named_parameters(&join_prefix(prefix, "emb"), out);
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
    }

    /// Loads predictor weights from a `SafeTensors` map under `prefix` (e.g. `"pred"`).
    ///
    /// When `allow_speaker_expand` is `true` and the checkpoint `voice_table` has fewer speaker
    /// rows than `self.cfg.num_speakers`, copies the existing speaker rows verbatim and leaves
    /// extra rows freshly initialized (for warm-starting multilingual fine-tuning from English
    /// `chotu_tts_v0_3.pt`).
    ///
    /// # Errors
    /// Returns [`AudioTrainError::InvalidArg`] on missing keys or incompatible shapes.
    pub fn load_safetensors(
        &self,
        dev: &Device<B>,
        st: &safetensors::SafeTensors<'_>,
        prefix: &str,
        allow_speaker_expand: bool,
    ) -> Result<()> {
        let mut map = BTreeMap::new();
        self.state_tensors(prefix, &mut map);
        let vt_key = join_prefix(prefix, "voice_table");
        for (name, param) in &map {
            let view = st
                .tensor(name)
                .map_err(|_| AudioTrainError::InvalidArg(format!("missing tensor `{name}`")))?;
            let (_st_shape, data) = read_f32_tensor(st, name)?;
            let target_dims = param.shape().dims().to_vec();
            let src_dims = view.shape();

            if name == &vt_key
                && allow_speaker_expand
                && src_dims.len() == 2
                && src_dims[1] == self.cfg.voice_dim
                && src_dims[0] < self.cfg.num_speakers
            {
                let mut cur = param.data().to_vec_f32()?;
                let n_copy = src_dims[0] * self.cfg.voice_dim;
                cur[..n_copy].copy_from_slice(&data[..n_copy]);
                param.set_data(Tensor::from_slice_f32(dev, &cur, target_dims)?);
                continue;
            }

            // Upstream stores lf0_mean/lf0_std as 0-D scalars `[]`; we store `[1]`.
            let scalar_ok = src_dims.is_empty() && target_dims == [1] && data.len() == 1;
            if !scalar_ok && src_dims != target_dims.as_slice() {
                return Err(AudioTrainError::InvalidArg(format!(
                    "tensor `{name}` shape mismatch: checkpoint {src_dims:?} != model \
                     {target_dims:?}"
                )));
            }
            param.set_data(Tensor::from_slice_f32(dev, &data, target_dims)?);
        }
        Ok(())
    }

    /// Applies upstream Chotu-TTS v0.3 stage freezing (`1 = dur path`, `2 = dec path` or full
    /// predictor when `train_all_in_s2_or_vt_s3` is `true`, `3 = full predictor`).
    pub fn apply_stage_freezing(&self, stage: u8, train_all_in_s2_or_vt_s3: bool) {
        let mut map = BTreeMap::new();
        self.state_tensors("pred", &mut map);
        for (name, param) in &map {
            if matches!(
                name.as_str(),
                "pred.lf0_mean" | "pred.lf0_std" | "pred.mcep_mean" | "pred.mcep_std"
            ) {
                param.set_requires_grad(false);
                continue;
            }
            let req = match stage {
                1 => {
                    name.starts_with("pred.dur_head")
                        || name.starts_with("pred.encoder")
                        || name.starts_with("pred.emb.")
                        || name == "pred.voice_table"
                }
                2 => {
                    train_all_in_s2_or_vt_s3
                        || name.starts_with("pred.dec_in")
                        || name.starts_with("pred.dec_spk_proj")
                        || name.starts_with("pred.dec_film")
                        || name.starts_with("pred.decoder")
                        || name.starts_with("pred.out_head")
                }
                _ => train_all_in_s2_or_vt_s3 || name != "pred.voice_table",
            };
            param.set_requires_grad(req);
        }
    }

    /// Looks up speaker embeddings `[B, 224]` and splits into `(enc_spk [B, 96], dec_spk [B,
    /// 128])`.
    ///
    /// # Errors
    /// Propagates indexing errors.
    pub fn lookup_speaker(&self, spk_ids: &Tensor<B>) -> Result<(Variable<B>, Variable<B>)> {
        let flat = spk_ids.reshape([spk_ids.numel()])?;
        let voice = self.voice_table.var().index_select(0, &flat)?;
        let enc_spk = voice.narrow(1, 0, self.cfg.enc_dim)?;
        let dec_spk = voice.narrow(1, self.cfg.enc_dim, self.cfg.dec_spk_dim())?;
        Ok((enc_spk, dec_spk))
    }

    /// Encodes phoneme IDs `[B, P]` and predicts log-durations `[B, P]`.
    ///
    /// # Errors
    /// Propagates execution errors.
    pub fn encode_phonemes(
        &self,
        ids: &Tensor<B>,
        enc_spk: &Variable<B>,
        p_mask_dev: Option<&Tensor<B>>,
        p_mask_host: Option<&[f32]>,
    ) -> Result<(Variable<B>, Variable<B>)> {
        let mut x = self.emb.forward(ids)?.add(&enc_spk.unsqueeze(1)?)?;
        if let Some(m) = p_mask_dev {
            x = x.mul(&Variable::constant(m.unsqueeze(-1)?))?;
        }
        let enc = self.encoder.forward(&x, p_mask_dev, p_mask_host, None)?;
        let h_dur = self.dur_head_0.forward(&enc)?.silu()?;
        let log_dur = self.dur_head_2.forward(&h_dur)?.squeeze(Some(-1))?;
        Ok((enc, log_dur))
    }

    /// Decodes frame-aligned encoder states `[B, T, 96]` + positional features `[B, T, 6]` into
    /// 80 Hz acoustic parameters.
    ///
    /// # Errors
    /// Propagates execution errors.
    pub fn decode_frames(
        &self,
        exp_enc: &Variable<B>,
        pos_feats: &Variable<B>,
        dec_spk: &Variable<B>,
        f_mask_dev: Option<&Tensor<B>>,
        f_mask_host: Option<&[f32]>,
    ) -> Result<PredictorOutput<B>> {
        let bsz = dec_spk.dims()[0];
        let cat_in = Variable::cat(&[exp_enc, pos_feats], -1)?;
        let mut h = self
            .dec_in
            .forward(&cat_in)?
            .add(&self.dec_spk_proj.forward(dec_spk)?.unsqueeze(1)?)?;
        if let Some(m) = f_mask_dev {
            h = h.mul(&Variable::constant(m.unsqueeze(-1)?))?;
        }
        let film = self
            .dec_film_2
            .forward(&self.dec_film_0.forward(dec_spk)?.silu()?)?
            .reshape([bsz, self.cfg.dec_loops, 2, self.cfg.dec_dim])?;
        h = self
            .decoder
            .forward(&h, f_mask_dev, f_mask_host, Some(&film))?;
        let out = self.out_head.forward(&h)?;
        self.split_outputs(&out, dec_spk)
    }

    fn split_outputs(
        &self,
        out: &Variable<B>,
        dec_spk: &Variable<B>,
    ) -> Result<PredictorOutput<B>> {
        let lf0_raw = out.narrow(2, 0, 1)?.squeeze(Some(2))?;
        let lf0 = lf0_raw
            .mul(&self.lf0_std.var())?
            .add(&self.lf0_mean.var())?
            .clamp(3.85, 6.2)?;
        let voi_logits = out.narrow(2, 1, 1)?.squeeze(Some(2))?;
        let voi = voi_logits.sigmoid()?;
        let mcep_raw = out.narrow(2, 2, self.cfg.n_mcep)?;
        let mcep = mcep_raw
            .mul(&self.mcep_std.var().reshape([1, 1, self.cfg.n_mcep])?)?
            .add(&self.mcep_mean.var().reshape([1, 1, self.cfg.n_mcep])?)?;
        let bap_s = 2 + self.cfg.n_mcep;
        let bap = out
            .narrow(2, bap_s, self.cfg.n_bap)?
            .sigmoid()?
            .affine(0.97, 0.03)?;
        let lat_s = bap_s + self.cfg.n_bap;
        let latent = out.narrow(2, lat_s, self.cfg.n_latent)?;
        let energy = out
            .narrow(2, lat_s + self.cfg.n_latent, 1)?
            .squeeze(Some(2))?;
        let dummy_dur = Variable::constant(Tensor::zeros(out.device(), [1, 1], DType::F32)?);
        Ok(PredictorOutput {
            log_dur: dummy_dur,
            lf0,
            voi_logits,
            voi,
            mcep,
            bap,
            latent,
            energy,
            dec_spk: dec_spk.clone(),
        })
    }

    /// Teacher-forced forward pass used in Stage 2 and Stage 3 training.
    ///
    /// `p2f` has shape `[B, T]` (`i32` indices into `0..P`).
    ///
    /// # Errors
    /// Propagates execution errors.
    pub fn forward_teacher_forced(
        &self,
        ids: &Tensor<B>,
        spk_ids: &Tensor<B>,
        p_mask_dev: &Tensor<B>,
        p_mask_host: &[f32],
        p2f_flat_idx: &Tensor<B>,
        pos_feats: &Tensor<B>,
        f_mask_dev: &Tensor<B>,
        f_mask_host: &[f32],
    ) -> Result<PredictorOutput<B>> {
        let (enc_spk, dec_spk) = self.lookup_speaker(spk_ids)?;
        let (enc, log_dur) =
            self.encode_phonemes(ids, &enc_spk, Some(p_mask_dev), Some(p_mask_host))?;
        let bsz = enc.dims()[0];
        let p_len = enc.dims()[1];
        let t_len = pos_feats.dims()[1];
        // Flatten [B, P, C] -> [B*P, C], index_select with pre-offset [B*T] indices -> [B, T, C].
        let exp_enc = enc
            .reshape([bsz * p_len, self.cfg.enc_dim])?
            .index_select(0, p2f_flat_idx)?
            .reshape([bsz, t_len, self.cfg.enc_dim])?;
        let mut out = self.decode_frames(
            &exp_enc,
            &Variable::constant(pos_feats.clone()),
            &dec_spk,
            Some(f_mask_dev),
            Some(f_mask_host),
        )?;
        out.log_dur = log_dur;
        Ok(out)
    }

    /// Full-utterance single-sample inference matching upstream `ChotuV03Predictor.infer_single`.
    ///
    /// Returns `(durs, PredictorOutput)`.
    ///
    /// # Errors
    /// Propagates execution errors.
    pub fn infer_single(
        &self,
        dev: &Device<B>,
        phoneme_ids: &[i32],
        spk_id: i32,
    ) -> Result<(Vec<usize>, PredictorOutput<B>)> {
        let ids_t = Tensor::from_slice_i32(dev, phoneme_ids, [1, phoneme_ids.len()])?;
        let spk_t = Tensor::from_slice_i32(dev, &[spk_id], [1])?;
        let (enc_spk, dec_spk) = self.lookup_speaker(&spk_t)?;
        let (enc, log_dur) = self.encode_phonemes(&ids_t, &enc_spk, None, None)?;
        let ld_vec = log_dur.data().to_vec_f32()?;
        let durs: Vec<usize> = ld_vec
            .iter()
            .map(|&v| v.clamp(0.0, 4.5).exp().round().max(1.0) as usize)
            .collect();
        let (idx_i32, pos_f32) = build_expansion_single_host(&durs, 0);
        let t_len = idx_i32.len();
        let idx_t = Tensor::from_slice_i32(dev, &idx_i32, [t_len])?;
        let exp_enc = enc
            .squeeze(Some(0))?
            .index_select(0, &idx_t)?
            .unsqueeze(0)?;
        let pos_t = Tensor::from_slice_f32(dev, &pos_f32, [1, t_len, N_POS_FEAT])?;
        let mut out =
            self.decode_frames(&exp_enc, &Variable::constant(pos_t), &dec_spk, None, None)?;
        out.log_dur = log_dur;
        Ok((durs, out))
    }
}

impl<B: PrimBackend> Module<B> for ChotuV03Predictor<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.state_tensors(prefix, out);
    }
}

/// Exact host builder for `ChotuV03Predictor.build_expansion_single`: returns `(p2f [T],
/// pos_feats [T * 6])`.
#[must_use]
pub fn build_expansion_single_host(durs: &[usize], frame_offset: usize) -> (Vec<i32>, Vec<f32>) {
    let t_len: usize = durs.iter().map(|&d| d.max(1)).sum();
    let mut p2f = Vec::with_capacity(t_len);
    let mut pos = Vec::with_capacity(t_len * N_POS_FEAT);
    let mut t_cur = 0usize;
    for (pi, &raw_d) in durs.iter().enumerate() {
        let d = raw_d.max(1);
        let dur_f = d as f32;
        let log_dur = dur_f.ln();
        for j in 0..d {
            let jf = j as f32;
            let frac = if d > 1 { jf / (dur_f - 1.0) } else { 0.5 };
            let pos_start = jf.min(10.0) / 10.0;
            let pos_end = (dur_f - 1.0 - jf).min(10.0) / 10.0;
            let t_abs = (t_cur + frame_offset) as f32;
            let stream_pos = (t_abs / 300.0).tanh();
            p2f.push(pi as i32);
            pos.extend_from_slice(&[frac, frac * frac, pos_start, pos_end, log_dur, stream_pos]);
            t_cur += 1;
        }
    }
    (p2f, pos)
}

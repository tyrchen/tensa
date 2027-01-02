//! Trainable `AuT` (`Qwen3-ASR` style) 3-layer chunked Conv2d + Sinusoidal PosEmb + Windowed
//! Full-Bidirectional Transformer `AudioTower` (`clade:DES-545` §4.4, `clade:PLAN-125` PR-4.2).
//!
//! Matches `tensa-qwen3-asr` (`Qwen3-ASR`) production inference mathematically:
//! - Splits `[B, 1, F_mel, T_mel]` along time into `chunk_size` (`2 * n_window = 100`) chunks,
//!   zero-padding only when `num_chunks > 1`.
//! - Applies 3x `Conv2d(k=3, s=2, p=1) + GELU`, reorders `[B*chunks, C, F_out, w3] -> [B*chunks,
//!   w3, C * F_out]`, projects via bias-free `conv_out`, and adds per-chunk sinusoidal positional
//!   embeddings (`sin` first half, `cos` second half, `base = 10_000`).
//! - Slices compacted frames to `total_valid = (num_chunks - 1) * w3 +
//!   aut_conv3_out_len(last_clen)`.
//! - Applies `num_layers` block-diagonal windowed bidirectional Transformer layers (`window_size`,
//!   LayerNorm `eps = 1e-5`, biased `q/k/v/out_proj`, biased `fc1 + GELU + fc2`) and `ln_post`.
#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use tensa_autograd::{Conv2dConfig, Variable, conv2d, layer_norm};
use tensa_core::{DType, DeviceKind};
use tensa_nn::Parameter;
use tensa_ops::TrainBackend;
use tensa_tensor::{Device, PrimBackend, Tensor};

use super::{
    ModalityEncoder, MultimodalWrapperConfig, NamedOptimParam, NamedTrainableParam, PolicyLinear,
    map_ag, map_t,
};
use crate::{
    error::{LmTrainError, Result},
    recipe_v2::SubmodulePolicy,
};

const fn default_aut_chunk_size() -> usize {
    100
}

const fn default_aut_max_source_positions() -> usize {
    1500
}

/// Computes the single-chunk output length after 3x `Conv2d(k=3, s=2, p=1)` downsampling.
#[must_use]
pub const fn aut_conv3_out_len(len: usize) -> usize {
    if len == 0 {
        return 0;
    }
    let f1 = (len - 1) / 2 + 1;
    let f2 = (f1 - 1) / 2 + 1;
    (f2 - 1) / 2 + 1
}

/// Computes the exact chunked `AuT` 3-layer stride-2 CNN output frame count for `input_len` mel
/// frames using `chunk_size` (`2 * n_window`, typically `100` -> `13` frames per full chunk).
#[must_use]
pub const fn aut_feat_out_len_chunked(input_len: usize, chunk_size: usize) -> usize {
    if input_len == 0 {
        return 0;
    }
    let c = if chunk_size == 0 { 1 } else { chunk_size };
    let full = input_len / c;
    let rem = input_len % c;
    full * aut_conv3_out_len(c) + aut_conv3_out_len(rem)
}

/// Builds `[length, channels]` sinusoidal positional embeddings in FP32 (`sin` first half, `cos`
/// second half, `max_timescale = 10_000`), matching `Qwen3-ASR` `SinusoidsPositionEmbedding`.
#[must_use]
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
pub fn build_sinusoidal_pos_emb_f32(length: usize, channels: usize) -> Vec<f32> {
    let half = channels / 2;
    if half <= 1 || length == 0 {
        return vec![0.0_f32; length * channels];
    }
    let log_inc = (10_000.0_f64).ln() / ((half - 1) as f64);
    let inv: Vec<f64> = (0..half).map(|i| (-log_inc * (i as f64)).exp()).collect();
    let mut out = vec![0.0_f32; length * channels];
    for pos in 0..length {
        let p = pos as f64;
        let row = pos * channels;
        for (i, &w) in inv.iter().enumerate() {
            let ang = p * w;
            out[row + i] = ang.sin() as f32;
            out[row + half + i] = ang.cos() as f32;
        }
    }
    out
}

/// Architecture parameters for a trainable `AuT` `AudioTower` (chunked 3-layer strided Conv2d stem,
/// per-chunk sinusoidal positional embeddings, and windowed full-bidirectional Transformer stack,
/// matching `Qwen3-ASR 0.6B/1.7B`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AuTAudioTowerConfig {
    /// Input mel frequency bins (e.g. `128`).
    pub num_mel_bins: usize,
    /// Intermediate 2D CNN channels (`downsample_hidden_size`, e.g. `480`).
    pub cnn_channels: usize,
    /// Audio Transformer hidden size (`d_model`, e.g. `896` or `1024`).
    pub d_model: usize,
    /// Attention heads in Audio Transformer.
    pub num_heads: usize,
    /// FFN intermediate dimension.
    pub ffn_dim: usize,
    /// Number of windowed Transformer layers.
    pub num_layers: usize,
    /// Window length in post-CNN frames (`win_cnn`, e.g. `104`).
    pub window_size: usize,
    /// Mel chunk length fed independently through the 3-layer Conv2d stem (`2 * n_window`, e.g.
    /// `100` frames = `1.0 s`).
    #[serde(default = "default_aut_chunk_size")]
    pub chunk_size: usize,
    /// Maximum sinusoidal positional embedding length (`1500` in Qwen3-ASR).
    #[serde(default = "default_aut_max_source_positions")]
    pub max_source_positions: usize,
}

#[derive(Debug, Clone)]
struct AudioTransformerBlock<B: PrimBackend> {
    ln1_w: Parameter<B>,
    ln1_b: Parameter<B>,
    q_proj: PolicyLinear<B>,
    k_proj: PolicyLinear<B>,
    v_proj: PolicyLinear<B>,
    o_proj: PolicyLinear<B>,
    ln2_w: Parameter<B>,
    ln2_b: Parameter<B>,
    fc1: PolicyLinear<B>,
    fc2: PolicyLinear<B>,
    num_heads: usize,
}

/// Trainable `AuT` 3-layer chunked Conv2d + Sinusoidal PosEmb + Windowed `AudioTower` Transformer
/// encoder (`clade:DES-545` §4.4, `clade:PLAN-125` PR-4.2).
#[derive(Debug, Clone)]
pub struct AuTAudioTower<B: PrimBackend> {
    cfg: AuTAudioTowerConfig,
    conv1_w: Parameter<B>,
    conv1_b: Parameter<B>,
    conv2_w: Parameter<B>,
    conv2_b: Parameter<B>,
    conv3_w: Parameter<B>,
    conv3_b: Parameter<B>,
    conv_out: PolicyLinear<B>,
    pos_emb_f32: Tensor<B>,
    pos_emb_bf16: Option<Tensor<B>>,
    layers: Vec<AudioTransformerBlock<B>>,
    ln_post_w: Parameter<B>,
    ln_post_b: Parameter<B>,
}

impl<B: PrimBackend + TrainBackend> AuTAudioTower<B> {
    /// Returns the tower architecture configuration.
    #[must_use]
    pub const fn config(&self) -> &AuTAudioTowerConfig {
        &self.cfg
    }

    /// Builds a trainable `AuT` `AudioTower` governed by `policy` (`Freeze | Lora | Dora | Qat |
    /// Full`).
    ///
    /// # Errors
    /// Propagates allocation or validation errors.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        dev: &Device<B>,
        cfg: AuTAudioTowerConfig,
        wrapper_cfg: &MultimodalWrapperConfig,
    ) -> Result<Self> {
        if cfg.num_mel_bins == 0
            || cfg.cnn_channels == 0
            || cfg.d_model == 0
            || cfg.num_heads == 0
            || !cfg.d_model.is_multiple_of(cfg.num_heads)
            || cfg.ffn_dim == 0
        {
            return Err(LmTrainError::Config(format!(
                "invalid AuTAudioTowerConfig: mel={}, cnn={}, d_model={}, heads={}, ffn={}",
                cfg.num_mel_bins, cfg.cnn_channels, cfg.d_model, cfg.num_heads, cfg.ffn_dim
            )));
        }
        let mut cfg = cfg;
        if cfg.chunk_size == 0 {
            cfg.chunk_size = default_aut_chunk_size();
        }
        if cfg.max_source_positions == 0 {
            cfg.max_source_positions = default_aut_max_source_positions();
        }

        let policy = wrapper_cfg.encoder_policy;
        let train_cnn = matches!(policy, SubmodulePolicy::Full | SubmodulePolicy::Qat);
        let c = cfg.cnn_channels;
        let d = cfg.d_model;
        let f_out = aut_conv3_out_len(cfg.num_mel_bins);

        let mk_conv = |c_out: usize, c_in: usize| -> Result<(Parameter<B>, Parameter<B>)> {
            let s = (1.0 / ((c_in * 9).max(1) as f32)).sqrt() * 0.5;
            let w = Tensor::randn(dev, [c_out, c_in, 3, 3])
                .map_err(map_t)?
                .mul_scalar(s)
                .map_err(map_t)?;
            let b = Tensor::zeros(dev, [c_out], DType::F32).map_err(map_t)?;
            Ok((
                Parameter::with_requires_grad(w, train_cnn),
                Parameter::with_requires_grad(b, train_cnn),
            ))
        };
        let (conv1_w, conv1_b) = mk_conv(c, 1)?;
        let (conv2_w, conv2_b) = mk_conv(c, c)?;
        let (conv3_w, conv3_b) = mk_conv(c, c)?;
        let enc_qat_bits = wrapper_cfg.effective_encoder_qat_bits();
        let mk_lin = |name: String, in_d: usize, out_d: usize, has_bias: bool| {
            PolicyLinear::new(
                dev,
                name,
                in_d,
                out_d,
                has_bias,
                policy,
                wrapper_cfg.adapter_rank,
                wrapper_cfg.adapter_alpha,
                enc_qat_bits,
                wrapper_cfg.qat_group_size,
            )
        };
        let conv_out = mk_lin("audio_tower.conv_out".to_owned(), c * f_out, d, false)?;

        let pos_len = cfg
            .max_source_positions
            .max(aut_conv3_out_len(cfg.chunk_size).max(16));
        let pos_vals = build_sinusoidal_pos_emb_f32(pos_len, d);
        let pos_emb_f32 = Tensor::from_slice_f32(dev, &pos_vals, [1, pos_len, d]).map_err(map_t)?;
        let pos_emb_bf16 = if dev.backend().caps().kind != DeviceKind::Cpu {
            Some(pos_emb_f32.to_dtype(DType::BF16).map_err(map_t)?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for l in 0..cfg.num_layers {
            let pfx = format!("audio_tower.layers.{l}");
            layers.push(AudioTransformerBlock {
                ln1_w: Parameter::with_requires_grad(
                    Tensor::ones(dev, [d], DType::F32).map_err(map_t)?,
                    train_cnn,
                ),
                ln1_b: Parameter::with_requires_grad(
                    Tensor::zeros(dev, [d], DType::F32).map_err(map_t)?,
                    train_cnn,
                ),
                q_proj: mk_lin(format!("{pfx}.self_attn.q_proj"), d, d, true)?,
                k_proj: mk_lin(format!("{pfx}.self_attn.k_proj"), d, d, true)?,
                v_proj: mk_lin(format!("{pfx}.self_attn.v_proj"), d, d, true)?,
                o_proj: mk_lin(format!("{pfx}.self_attn.out_proj"), d, d, true)?,
                ln2_w: Parameter::with_requires_grad(
                    Tensor::ones(dev, [d], DType::F32).map_err(map_t)?,
                    train_cnn,
                ),
                ln2_b: Parameter::with_requires_grad(
                    Tensor::zeros(dev, [d], DType::F32).map_err(map_t)?,
                    train_cnn,
                ),
                fc1: mk_lin(format!("{pfx}.fc1"), d, cfg.ffn_dim, true)?,
                fc2: mk_lin(format!("{pfx}.fc2"), cfg.ffn_dim, d, true)?,
                num_heads: cfg.num_heads,
            });
        }

        let ln_post_w = Parameter::with_requires_grad(
            Tensor::ones(dev, [d], DType::F32).map_err(map_t)?,
            train_cnn,
        );
        let ln_post_b = Parameter::with_requires_grad(
            Tensor::zeros(dev, [d], DType::F32).map_err(map_t)?,
            train_cnn,
        );

        Ok(Self {
            cfg,
            conv1_w,
            conv1_b,
            conv2_w,
            conv2_b,
            conv3_w,
            conv3_b,
            conv_out,
            pos_emb_f32,
            pos_emb_bf16,
            layers,
            ln_post_w,
            ln_post_b,
        })
    }

    fn pos_emb_slice(&self, w3: usize, dtype: DType) -> Result<Tensor<B>> {
        let cached_len = self.pos_emb_f32.dims()[1];
        if w3 <= cached_len {
            if dtype == DType::BF16
                && let Some(ref pb) = self.pos_emb_bf16
            {
                return pb.narrow(1, 0, w3).map_err(map_t);
            }
            let slice = self.pos_emb_f32.narrow(1, 0, w3).map_err(map_t)?;
            return if dtype == DType::F32 {
                Ok(slice)
            } else {
                slice.to_dtype(dtype).map_err(map_t)
            };
        }
        let vals = build_sinusoidal_pos_emb_f32(w3, self.cfg.d_model);
        let t = Tensor::from_slice_f32(self.pos_emb_f32.device(), &vals, [1, w3, self.cfg.d_model])
            .map_err(map_t)?;
        if dtype == DType::F32 {
            Ok(t)
        } else {
            t.to_dtype(dtype).map_err(map_t)
        }
    }
}

impl<B: PrimBackend + TrainBackend> ModalityEncoder<B> for AuTAudioTower<B> {
    fn encode(&self, mel: &Variable<B>) -> Result<Variable<B>> {
        // Expect `[B, 1, F_mel, T_mel]`.
        let mel_dims = mel.dims();
        if mel_dims.len() != 4 || mel_dims[1] != 1 || mel_dims[3] == 0 {
            return Err(LmTrainError::InvalidInput(format!(
                "AuTAudioTower expects [B, 1, F_mel, T_mel] with T_mel >= 1, got {mel_dims:?}"
            )));
        }
        let (batch, f_mel, t_mel) = (mel_dims[0], mel_dims[2], mel_dims[3]);
        let chunk_size = self.cfg.chunk_size.max(1);
        let num_chunks = t_mel.div_ceil(chunk_size);
        let last_clen = t_mel - (num_chunks - 1) * chunk_size;

        // Chunked 2*n_window (100-frame) 2D Conv stem matching `Qwen3Asr::run_cnn_chunk_batch`:
        // single chunk passes unpadded; multi-chunk pads trailing chunk to `chunk_size` and
        // batches `[B * num_chunks, 1, F_mel, chunk_size]` through all 3 stride-2 Conv2d layers.
        let chunked = if num_chunks == 1 {
            mel.clone()
        } else {
            let padded_t = num_chunks * chunk_size;
            let mel_padded = if padded_t > t_mel {
                let pad_zeros = Variable::constant(
                    Tensor::zeros(
                        mel.device(),
                        [batch, 1, f_mel, padded_t - t_mel],
                        mel.dtype(),
                    )
                    .map_err(map_t)?,
                );
                Variable::cat(&[mel, &pad_zeros], 3).map_err(map_ag)?
            } else {
                mel.clone()
            };
            mel_padded
                .reshape([batch, f_mel, num_chunks, chunk_size])
                .map_err(map_ag)?
                .permute(&[0, 2, 1, 3])
                .map_err(map_ag)?
                .reshape([batch * num_chunks, 1, f_mel, chunk_size])
                .map_err(map_ag)?
        };

        let c2_cfg = Conv2dConfig {
            stride: (2, 2),
            padding: (1, 1),
            dilation: (1, 1),
            groups: 1,
        };
        let h1 = conv2d(
            &chunked,
            &self.conv1_w.var(),
            Some(&self.conv1_b.var()),
            c2_cfg,
        )
        .map_err(map_ag)?
        .gelu()
        .map_err(map_ag)?;
        let h2 = conv2d(&h1, &self.conv2_w.var(), Some(&self.conv2_b.var()), c2_cfg)
            .map_err(map_ag)?
            .gelu()
            .map_err(map_ag)?;
        let h3 = conv2d(&h2, &self.conv3_w.var(), Some(&self.conv3_b.var()), c2_cfg)
            .map_err(map_ag)?
            .gelu()
            .map_err(map_ag)?;

        // Reorder `[B*chunks, C, F_out, w3]` -> `[B*chunks, w3, C * F_out]` (`cf = c * F_out + f`).
        let h3_dims = h3.dims();
        let (bc, c_out, f_out, w3) = (h3_dims[0], h3_dims[1], h3_dims[2], h3_dims[3]);
        let flat = h3
            .permute(&[0, 3, 1, 2])
            .map_err(map_ag)?
            .reshape([bc, w3, c_out * f_out])
            .map_err(map_ag)?;
        let proj = self.conv_out.forward(&flat)?;

        // Add per-chunk sinusoidal positional embeddings (`pos_emb[0..w3]`), matching
        // `audio_infer_add_pos_emb_chunks` and HF `Qwen3-ASR`.
        let pos_slice = self.pos_emb_slice(w3, proj.dtype())?;
        let with_pos = proj
            .add(&Variable::constant(pos_slice))
            .map_err(map_ag)?
            .reshape([batch, num_chunks * w3, self.cfg.d_model])
            .map_err(map_ag)?;

        let total_valid = (num_chunks - 1) * w3 + aut_conv3_out_len(last_clen);
        let mut hidden = if total_valid < num_chunks * w3 {
            with_pos.narrow(1, 0, total_valid).map_err(map_ag)?
        } else {
            with_pos
        };
        let t_out = total_valid;

        // Windowed Full-Bidirectional Transformer layers (`win_cnn`) — unified path guarantees
        // `Freeze | Lora | Dora | Qat | Full` policies on q/k/v/o/fc1/fc2 for all sequence lengths.
        let win = self.cfg.window_size.max(1);
        let hd = self.cfg.d_model / self.cfg.num_heads.max(1);
        for blk in &self.layers {
            let norm1 = layer_norm(
                &hidden,
                Some(&blk.ln1_w.var()),
                Some(&blk.ln1_b.var()),
                1e-5,
            )
            .map_err(map_ag)?;
            let mut chunks = Vec::new();
            let mut t0 = 0_usize;
            while t0 < t_out {
                let wlen = (t_out - t0).min(win);
                let slice = if t0 == 0 && wlen == t_out {
                    norm1.clone()
                } else {
                    norm1.narrow(1, t0, wlen).map_err(map_ag)?
                };
                let q = blk.q_proj.forward(&slice)?;
                let k = blk.k_proj.forward(&slice)?;
                let v = blk.v_proj.forward(&slice)?;
                let q4 = q
                    .reshape([batch, wlen, blk.num_heads, hd])
                    .map_err(map_ag)?
                    .permute(&[0, 2, 1, 3])
                    .map_err(map_ag)?;
                let k4 = k
                    .reshape([batch, wlen, blk.num_heads, hd])
                    .map_err(map_ag)?
                    .permute(&[0, 2, 1, 3])
                    .map_err(map_ag)?;
                let v4 = v
                    .reshape([batch, wlen, blk.num_heads, hd])
                    .map_err(map_ag)?
                    .permute(&[0, 2, 1, 3])
                    .map_err(map_ag)?;
                let ctx = tensa_autograd::sdpa_general(&q4, &k4, &v4, None, false, None)
                    .map_err(map_ag)?
                    .permute(&[0, 2, 1, 3])
                    .map_err(map_ag)?
                    .reshape([batch, wlen, self.cfg.d_model])
                    .map_err(map_ag)?;
                chunks.push(ctx);
                t0 += wlen;
            }
            let attn_out = if chunks.len() == 1 {
                chunks.remove(0)
            } else {
                let refs: Vec<&Variable<B>> = chunks.iter().collect();
                Variable::cat(&refs, 1).map_err(map_ag)?
            };
            let proj_attn = blk.o_proj.forward(&attn_out)?;
            hidden = hidden.add(&proj_attn).map_err(map_ag)?;

            let norm2 = layer_norm(
                &hidden,
                Some(&blk.ln2_w.var()),
                Some(&blk.ln2_b.var()),
                1e-5,
            )
            .map_err(map_ag)?;
            let ffn = blk
                .fc2
                .forward(&blk.fc1.forward(&norm2)?.gelu().map_err(map_ag)?)?;
            hidden = hidden.add(&ffn).map_err(map_ag)?;
        }

        layer_norm(
            &hidden,
            Some(&self.ln_post_w.var()),
            Some(&self.ln_post_b.var()),
            1e-5,
        )
        .map_err(map_ag)
    }

    fn collect_trainable_params(&self, lr_scale: f32, out: &mut Vec<NamedTrainableParam<B>>) {
        let mut optim_params = Vec::new();
        self.collect_optim_params(lr_scale, &mut optim_params);
        for p in optim_params {
            out.push(NamedTrainableParam {
                name: p.name,
                var: p.param.var(),
                lr_scale: p.lr_scale,
                apply_weight_decay: p.apply_weight_decay,
            });
        }
    }

    fn collect_optim_params(&self, lr_scale: f32, out: &mut Vec<NamedOptimParam<B>>) {
        for (name, param, wd) in [
            ("audio_tower.conv1.weight", &self.conv1_w, true),
            ("audio_tower.conv1.bias", &self.conv1_b, false),
            ("audio_tower.conv2.weight", &self.conv2_w, true),
            ("audio_tower.conv2.bias", &self.conv2_b, false),
            ("audio_tower.conv3.weight", &self.conv3_w, true),
            ("audio_tower.conv3.bias", &self.conv3_b, false),
            ("audio_tower.ln_post.weight", &self.ln_post_w, false),
            ("audio_tower.ln_post.bias", &self.ln_post_b, false),
        ] {
            if param.requires_grad() {
                out.push(NamedOptimParam {
                    name: name.to_owned(),
                    param: param.clone(),
                    lr_scale,
                    apply_weight_decay: wd,
                });
            }
        }
        self.conv_out.collect_optim_params(lr_scale, out);
        for (l, blk) in self.layers.iter().enumerate() {
            for (sfx, param) in [
                ("ln1.weight", &blk.ln1_w),
                ("ln1.bias", &blk.ln1_b),
                ("ln2.weight", &blk.ln2_w),
                ("ln2.bias", &blk.ln2_b),
            ] {
                if param.requires_grad() {
                    out.push(NamedOptimParam {
                        name: format!("audio_tower.layers.{l}.{sfx}"),
                        param: param.clone(),
                        lr_scale,
                        apply_weight_decay: false,
                    });
                }
            }
            blk.q_proj.collect_optim_params(lr_scale, out);
            blk.k_proj.collect_optim_params(lr_scale, out);
            blk.v_proj.collect_optim_params(lr_scale, out);
            blk.o_proj.collect_optim_params(lr_scale, out);
            blk.fc1.collect_optim_params(lr_scale, out);
            blk.fc2.collect_optim_params(lr_scale, out);
        }
    }

    fn collect_all_parameters(&self, out: &mut BTreeMap<String, Parameter<B>>) {
        for (name, param) in [
            ("audio_tower.conv1.weight", &self.conv1_w),
            ("audio_tower.conv1.bias", &self.conv1_b),
            ("audio_tower.conv2.weight", &self.conv2_w),
            ("audio_tower.conv2.bias", &self.conv2_b),
            ("audio_tower.conv3.weight", &self.conv3_w),
            ("audio_tower.conv3.bias", &self.conv3_b),
            ("audio_tower.ln_post.weight", &self.ln_post_w),
            ("audio_tower.ln_post.bias", &self.ln_post_b),
        ] {
            out.insert(name.to_owned(), param.clone());
        }
        self.conv_out.collect_all_parameters(out);
        for (l, blk) in self.layers.iter().enumerate() {
            for (sfx, param) in [
                ("ln1.weight", &blk.ln1_w),
                ("ln1.bias", &blk.ln1_b),
                ("ln2.weight", &blk.ln2_w),
                ("ln2.bias", &blk.ln2_b),
            ] {
                out.insert(format!("audio_tower.layers.{l}.{sfx}"), param.clone());
            }
            blk.q_proj.collect_all_parameters(out);
            blk.k_proj.collect_all_parameters(out);
            blk.v_proj.collect_all_parameters(out);
            blk.o_proj.collect_all_parameters(out);
            blk.fc1.collect_all_parameters(out);
            blk.fc2.collect_all_parameters(out);
        }
    }

    fn set_qat_active(&self, active: bool) {
        self.conv_out.set_qat_active(active);
        for blk in &self.layers {
            blk.q_proj.set_qat_active(active);
            blk.k_proj.set_qat_active(active);
            blk.v_proj.set_qat_active(active);
            blk.o_proj.set_qat_active(active);
            blk.fc1.set_qat_active(active);
            blk.fc2.set_qat_active(active);
        }
    }
}

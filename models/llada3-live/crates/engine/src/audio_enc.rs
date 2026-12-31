//! 16 kHz Whisper 128-bin Log-Mel frontend and AuT Left-8 streaming audio encoder
//! (`LLaDA3LiveAudioEncoder`, `clade:RFC-175`, `clade:DES-598`).
//!
//! Reuses `tensa_ops::SharedAudioInferOps` (`im2col_3x3_s2_p1`, `gemm_tiled`, `conv_reorder`,
//! `layer_norm`, `add_bias_act`, `windowed_mha`) for zero-copy Metal & CUDA acceleration.
#![forbid(unsafe_code)]

use std::{collections::VecDeque, f32::consts::PI, path::Path, sync::Arc};

use half::bf16;
use realfft::{RealFftPlanner, RealToComplex};
use tensa_core::{Backend, CommandList, DeviceBuffer, Placement, SafetensorsRepo};
use tensa_ops::{
    AudioInferBiasActParams, AudioInferConvReorderParams, AudioInferGemmParams,
    AudioInferIm2ColParams, AudioInferNormParams, AudioInferWindowedMhaParams, LoadTimeQuantBits,
    SharedLinearWeight,
};

use crate::{
    config::{AudioEncoderConfig, DUPLEX_CHUNK_SAMPLES, WeightPrecision},
    error::{Llada3Error, Result},
    ops::Llada3Ops,
    weights::{TensorSource, read_bf16, read_bf16_shape},
};

/// Whisper-compatible 128-bin Log-Mel extractor (`sr=16000, n_fft=400, hop=160`).
pub struct WhisperLogMel {
    n_fft: usize,
    hop_length: usize,
    n_mels: usize,
    window: Vec<f32>,
    mel_filters: Vec<f32>, // [n_mels, n_fft/2 + 1]
    fft: Arc<dyn RealToComplex<f32>>,
}

impl std::fmt::Debug for WhisperLogMel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WhisperLogMel")
            .field("n_fft", &self.n_fft)
            .field("hop_length", &self.hop_length)
            .field("n_mels", &self.n_mels)
            .finish_non_exhaustive()
    }
}

impl WhisperLogMel {
    /// Builds the 128-bin Slaney Mel filterbank matching HuggingFace `WhisperFeatureExtractor`.
    #[must_use]
    pub fn new(n_mels: usize) -> Self {
        let n_fft = 400usize;
        let hop_length = 160usize;
        let n_freqs = n_fft / 2 + 1;
        let sr = 16_000.0_f32;

        let window: Vec<f32> = (0..n_fft)
            .map(|i| 0.5 * (1.0 - (2.0 * PI * (i as f32) / (n_fft as f32)).cos()))
            .collect();

        // Slaney mel scale
        let hz_to_mel = |f: f32| -> f32 {
            let min_log_hz = 1000.0_f32;
            let min_log_mel = 15.0_f32;
            let logstep = 27.0_f32 / (6.4_f32).ln();
            if f >= min_log_hz {
                min_log_mel + (f / min_log_hz).ln() * logstep
            } else {
                3.0 * f / 200.0
            }
        };
        let mel_to_hz = |m: f32| -> f32 {
            let min_log_hz = 1000.0_f32;
            let min_log_mel = 15.0_f32;
            let logstep = (6.4_f32).ln() / 27.0_f32;
            if m >= min_log_mel {
                min_log_hz * ((m - min_log_mel) * logstep).exp()
            } else {
                200.0 * m / 3.0
            }
        };

        let mel_min = hz_to_mel(0.0);
        let mel_max = hz_to_mel(sr * 0.5);
        let pts: Vec<f32> = (0..=n_mels + 1)
            .map(|i| mel_to_hz(mel_min + (mel_max - mel_min) * (i as f32) / ((n_mels + 1) as f32)))
            .collect();
        let fft_freqs: Vec<f32> = (0..n_freqs)
            .map(|k| (sr * 0.5) * (k as f32) / ((n_freqs - 1) as f32))
            .collect();

        let mut mel_filters = vec![0.0_f32; n_mels * n_freqs];
        for m in 0..n_mels {
            let (f_l, f_c, f_r) = (pts[m], pts[m + 1], pts[m + 2]);
            let enorm = 2.0 / (f_r - f_l).max(1e-12);
            for k in 0..n_freqs {
                let f = fft_freqs[k];
                let w = if f >= f_l && f <= f_c {
                    (f - f_l) / (f_c - f_l).max(1e-12)
                } else if f > f_c && f <= f_r {
                    (f_r - f) / (f_r - f_c).max(1e-12)
                } else {
                    0.0
                };
                mel_filters[m * n_freqs + k] = w * enorm;
            }
        }

        let mut planner = RealFftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(n_fft);
        Self {
            n_fft,
            hop_length,
            n_mels,
            window,
            mel_filters,
            fft,
        }
    }

    /// Extracts `[n_mels, target_frames]` log-mel features (padded to `target_frames`, typically
    /// `2 * n_window = 100`) from a 400 ms (`6400`-sample) 16 kHz mono chunk.
    ///
    /// # Errors
    ///
    /// Returns [`Llada3Error::InvalidArg`] if `samples` has wrong length or contains non-finite
    /// values.
    pub fn extract_chunk(&self, samples: &[f32], target_frames: usize) -> Result<Vec<f32>> {
        if samples.len() != DUPLEX_CHUNK_SAMPLES {
            return Err(Llada3Error::invalid_arg(
                "audio_chunk",
                format!(
                    "expected exactly {DUPLEX_CHUNK_SAMPLES} samples (400ms @ 16kHz), got {}",
                    samples.len()
                ),
            ));
        }
        if !samples.iter().all(|v| v.is_finite()) {
            return Err(Llada3Error::invalid_arg(
                "audio_chunk",
                "audio chunk contains NaN or Inf",
            ));
        }

        let pad = self.n_fft / 2;
        let mut padded = vec![0.0_f32; samples.len() + 2 * pad];
        padded[pad..pad + samples.len()].copy_from_slice(samples);
        // Reflect pad edges matching librosa/Whisper STFT
        for i in 0..pad {
            padded[pad - 1 - i] = samples[i + 1];
            padded[pad + samples.len() + i] = samples[samples.len() - 2 - i];
        }

        let n_frames = (samples.len() / self.hop_length).min(target_frames);
        let n_freqs = self.n_fft / 2 + 1;
        let mut power = vec![0.0_f32; n_frames * n_freqs];
        let mut frame_in = vec![0.0_f32; self.n_fft];
        let mut spectrum = self.fft.make_output_vec();
        let mut scratch = self.fft.make_scratch_vec();

        for f in 0..n_frames {
            let start = f * self.hop_length;
            for i in 0..self.n_fft {
                frame_in[i] = padded[start + i] * self.window[i];
            }
            let _ = self
                .fft
                .process_with_scratch(&mut frame_in, &mut spectrum, &mut scratch);
            for (k, c) in spectrum.iter().enumerate() {
                power[f * n_freqs + k] = c.re * c.re + c.im * c.im;
            }
        }

        // Mel projection + log10 dynamic range compression (max - 8.0, (x + 4) / 4)
        let mut mel = vec![0.0_f32; self.n_mels * target_frames];
        let mut max_val = f32::NEG_INFINITY;
        for m in 0..self.n_mels {
            for f in 0..n_frames {
                let mut acc = 0.0_f32;
                let f_off = m * n_freqs;
                let p_off = f * n_freqs;
                for k in 0..n_freqs {
                    acc += self.mel_filters[f_off + k] * power[p_off + k];
                }
                let lv = acc.max(1e-10).log10();
                mel[m * target_frames + f] = lv;
                if lv > max_val {
                    max_val = lv;
                }
            }
        }
        let floor = max_val - 8.0;
        for m in 0..self.n_mels {
            for f in 0..n_frames {
                let idx = m * target_frames + f;
                mel[idx] = (mel[idx].max(floor) + 4.0) * 0.25;
            }
        }
        Ok(mel)
    }
}

/// Weights for one AuT Transformer encoder layer.
#[derive(Debug)]
pub struct AuTLayerWeights<B: Backend> {
    /// Pre-attention LayerNorm weight `[d_model]` BF16.
    pub ln1_w: B::Buffer,
    /// Pre-attention LayerNorm bias `[d_model]` BF16.
    pub ln1_b: B::Buffer,
    /// Fused QKV projection `[3 * d_model, d_model]`.
    pub qkv_w: SharedLinearWeight<B>,
    /// QKV bias `[3 * d_model]` BF16.
    pub qkv_b: B::Buffer,
    /// Output projection `[d_model, d_model]`.
    pub out_w: SharedLinearWeight<B>,
    /// Output bias `[d_model]` BF16.
    pub out_b: B::Buffer,
    /// Post-attention LayerNorm weight `[d_model]` BF16.
    pub ln2_w: B::Buffer,
    /// Post-attention LayerNorm bias `[d_model]` BF16.
    pub ln2_b: B::Buffer,
    /// FFN FC1 `[ffn_dim, d_model]`.
    pub fc1_w: SharedLinearWeight<B>,
    /// FFN FC1 bias `[ffn_dim]` BF16.
    pub fc1_b: B::Buffer,
    /// FFN FC2 `[d_model, ffn_dim]`.
    pub fc2_w: SharedLinearWeight<B>,
    /// FFN FC2 bias `[d_model]` BF16.
    pub fc2_b: B::Buffer,
}

/// Complete GPU-resident weights for `LLaDA3LiveAudioEncoder` + `LLaDA3LiveMultiModalProjector`.
#[derive(Debug)]
pub struct AudioEncoderWeights<B: Backend> {
    /// Encoder hyperparameters.
    pub cfg: AudioEncoderConfig,
    /// 3-stage Conv2d weights `[C_out, C_in * 9]` BF16.
    pub conv_w: [B::Buffer; 3],
    /// 3-stage Conv2d biases `[C_out]` BF16.
    pub conv_b: [B::Buffer; 3],
    /// CNN output linear `[d_model, C * ceil(mel/8)]`.
    pub conv_out: SharedLinearWeight<B>,
    /// 32 Transformer encoder layers.
    pub layers: Vec<AuTLayerWeights<B>>,
    /// Final LayerNorm weight & bias `[d_model]` BF16.
    pub final_ln_w: B::Buffer,
    /// Final LayerNorm bias `[d_model]` BF16.
    pub final_ln_b: B::Buffer,
    /// 2-layer Multimodal Projector: `fc1 [adapter_hidden, d_model]` + bias.
    pub proj1_w: SharedLinearWeight<B>,
    /// Projector FC1 bias `[adapter_hidden]` BF16.
    pub proj1_b: B::Buffer,
    /// Projector FC2 `[adapter_output, adapter_hidden]`.
    pub proj2_w: SharedLinearWeight<B>,
    /// Projector FC2 bias `[adapter_output]` BF16.
    pub proj2_b: B::Buffer,
    /// Precomputed sinusoidal positional embedding `[cnn_steps, d_model]` BF16.
    pub pos_emb: Vec<bf16>,
}

impl<B: Backend> AudioEncoderWeights<B> {
    /// Loads AuT Left-8 audio encoder & multimodal projector weights from a single-file or sharded
    /// `thinker/` checkpoint directory via `SafetensorsRepo`.
    ///
    /// Resolves upstream `thinker.audio_encoder.*` / `audio_encoder.*` keys first (falling back to
    /// `audio_tower.*` if present) and transposes PyTorch OIHW `[C_out, C_in, 3, 3]` convolution
    /// kernels into OHWI `[C_out, 3, 3, C_in]` required by `audio_infer_im2col_3x3_s2_p1`.
    ///
    /// # Errors
    ///
    /// Propagates I/O, safetensors, shape, validation, or GPU upload errors.
    pub fn load_from_dir(
        dev: &B,
        thinker_dir: &Path,
        cfg: AudioEncoderConfig,
        precision: WeightPrecision,
    ) -> Result<Self> {
        cfg.validate()?;
        let st = SafetensorsRepo::open(thinker_dir)?;
        let (prefix, at) = if st.contains_tensor("thinker.audio_encoder.conv1.weight") {
            ("thinker.", "thinker.audio_encoder".to_owned())
        } else if st.contains_tensor("audio_encoder.conv1.weight") {
            ("", "audio_encoder".to_owned())
        } else if st.contains_tensor("thinker.audio_tower.conv1.weight") {
            ("thinker.", "thinker.audio_tower".to_owned())
        } else {
            ("", "audio_tower".to_owned())
        };
        let qbits = match precision {
            WeightPrecision::Bf16 => LoadTimeQuantBits::None,
            WeightPrecision::MixedQ4Q8 => LoadTimeQuantBits::Q8,
            WeightPrecision::FullQ4 => LoadTimeQuantBits::Q4,
        };
        let dh = cfg.downsample_hidden_size;
        let dm = cfg.d_model;
        let ffn = cfg.encoder_ffn_dim;
        let f3 = cfg.num_mel_bins.div_ceil(8);

        let c1_oihw = read_bf16_shape(&st, &format!("{at}.conv1.weight"), &[dh, 1, 3, 3])?;
        let c2_oihw = read_bf16_shape(&st, &format!("{at}.conv2.weight"), &[dh, dh, 3, 3])?;
        let c3_oihw = read_bf16_shape(&st, &format!("{at}.conv3.weight"), &[dh, dh, 3, 3])?;
        let conv_w = [
            dev.device_buffer_from_slice(&transpose_oihw_to_ohwi_bf16(&c1_oihw, dh, 1, 3, 3))?,
            dev.device_buffer_from_slice(&transpose_oihw_to_ohwi_bf16(&c2_oihw, dh, dh, 3, 3))?,
            dev.device_buffer_from_slice(&transpose_oihw_to_ohwi_bf16(&c3_oihw, dh, dh, 3, 3))?,
        ];
        let conv_b = [
            dev.device_buffer_from_slice(&read_bf16(&st, &format!("{at}.conv1.bias"))?)?,
            dev.device_buffer_from_slice(&read_bf16(&st, &format!("{at}.conv2.bias"))?)?,
            dev.device_buffer_from_slice(&read_bf16(&st, &format!("{at}.conv3.bias"))?)?,
        ];
        let conv_out = SharedLinearWeight::from_bf16_bytes(
            dev,
            &read_bf16(&st, &format!("{at}.conv_out.weight"))?,
            dm,
            dh * f3,
            qbits,
            true,
        )?;

        let mut layers = Vec::with_capacity(cfg.encoder_layers);
        for i in 0..cfg.encoder_layers {
            let lp = format!("{at}.layers.{i}");
            let mut qkv_w = read_bf16(&st, &format!("{lp}.self_attn.q_proj.weight"))?;
            qkv_w.extend_from_slice(&read_bf16(&st, &format!("{lp}.self_attn.k_proj.weight"))?);
            qkv_w.extend_from_slice(&read_bf16(&st, &format!("{lp}.self_attn.v_proj.weight"))?);
            let mut qkv_b = read_bf16(&st, &format!("{lp}.self_attn.q_proj.bias"))?;
            qkv_b.extend_from_slice(&read_bf16(&st, &format!("{lp}.self_attn.k_proj.bias"))?);
            qkv_b.extend_from_slice(&read_bf16(&st, &format!("{lp}.self_attn.v_proj.bias"))?);
            layers.push(AuTLayerWeights {
                ln1_w: dev.device_buffer_from_slice(&read_bf16(
                    &st,
                    &format!("{lp}.self_attn_layer_norm.weight"),
                )?)?,
                ln1_b: dev.device_buffer_from_slice(&read_bf16(
                    &st,
                    &format!("{lp}.self_attn_layer_norm.bias"),
                )?)?,
                qkv_w: SharedLinearWeight::from_bf16_bytes(dev, &qkv_w, 3 * dm, dm, qbits, true)?,
                qkv_b: dev.device_buffer_from_slice(&qkv_b)?,
                out_w: SharedLinearWeight::from_bf16_bytes(
                    dev,
                    &read_bf16(&st, &format!("{lp}.self_attn.out_proj.weight"))?,
                    dm,
                    dm,
                    qbits,
                    true,
                )?,
                out_b: dev.device_buffer_from_slice(&read_bf16(
                    &st,
                    &format!("{lp}.self_attn.out_proj.bias"),
                )?)?,
                ln2_w: dev.device_buffer_from_slice(&read_bf16(
                    &st,
                    &format!("{lp}.final_layer_norm.weight"),
                )?)?,
                ln2_b: dev.device_buffer_from_slice(&read_bf16(
                    &st,
                    &format!("{lp}.final_layer_norm.bias"),
                )?)?,
                fc1_w: SharedLinearWeight::from_bf16_bytes(
                    dev,
                    &read_bf16(&st, &format!("{lp}.fc1.weight"))?,
                    ffn,
                    dm,
                    qbits,
                    true,
                )?,
                fc1_b: dev.device_buffer_from_slice(&read_bf16(&st, &format!("{lp}.fc1.bias"))?)?,
                fc2_w: SharedLinearWeight::from_bf16_bytes(
                    dev,
                    &read_bf16(&st, &format!("{lp}.fc2.weight"))?,
                    dm,
                    ffn,
                    qbits,
                    true,
                )?,
                fc2_b: dev.device_buffer_from_slice(&read_bf16(&st, &format!("{lp}.fc2.bias"))?)?,
            });
        }

        let final_ln_w =
            dev.device_buffer_from_slice(&read_bf16(&st, &format!("{at}.layer_norm.weight"))?)?;
        let final_ln_b =
            dev.device_buffer_from_slice(&read_bf16(&st, &format!("{at}.layer_norm.bias"))?)?;
        let mm = format!("{prefix}multi_modal_projector.projector");
        let proj1_w = SharedLinearWeight::from_bf16_bytes(
            dev,
            &read_bf16(&st, &format!("{mm}.0.weight"))?,
            cfg.adapter_hidden_dim,
            dm,
            qbits,
            true,
        )?;
        let proj1_b = dev.device_buffer_from_slice(&read_bf16(&st, &format!("{mm}.0.bias"))?)?;
        let proj2_w = SharedLinearWeight::from_bf16_bytes(
            dev,
            &read_bf16(&st, &format!("{mm}.2.weight"))?,
            cfg.adapter_output_dim,
            cfg.adapter_hidden_dim,
            qbits,
            true,
        )?;
        let proj2_b = dev.device_buffer_from_slice(&read_bf16(&st, &format!("{mm}.2.bias"))?)?;

        let steps = (cfg.n_window * 2).div_ceil(8);
        let pos_emb = build_sinusoidal_pos_bf16(steps, dm);
        Ok(Self {
            cfg,
            conv_w,
            conv_b,
            conv_out,
            layers,
            final_ln_w,
            final_ln_b,
            proj1_w,
            proj1_b,
            proj2_w,
            proj2_b,
            pos_emb,
        })
    }

    /// Builds deterministic synthetic weights (full or scaled-down dimensions) for E2E testing
    /// and hardware benchmarking without requiring checkpoint downloads.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation/quantization errors.
    pub fn synthetic(
        dev: &B,
        cfg: AudioEncoderConfig,
        precision: WeightPrecision,
        seed: u64,
    ) -> Result<Self> {
        cfg.validate()?;
        let qbits = match precision {
            WeightPrecision::Bf16 => LoadTimeQuantBits::None,
            WeightPrecision::MixedQ4Q8 => LoadTimeQuantBits::Q8,
            WeightPrecision::FullQ4 => LoadTimeQuantBits::Q4,
        };
        let mut s = seed.wrapping_add(0xA070_0001);
        let mut next_bf16 = |n: usize, scale: f32| -> Vec<u8> {
            let mut out = Vec::with_capacity(n * 2);
            for _ in 0..n {
                s = s
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
                let v = (u * 2.0 - 1.0) * scale;
                out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
            out
        };
        let ones_bf16 = |n: usize| -> Vec<u8> {
            let one = bf16::from_f32(1.0).to_le_bytes();
            let mut out = Vec::with_capacity(n * 2);
            for _ in 0..n {
                out.extend_from_slice(&one);
            }
            out
        };
        let zeros_bf16 = |n: usize| -> Vec<u8> { vec![0u8; n * 2] };

        let dh = cfg.downsample_hidden_size;
        let dm = cfg.d_model;
        let ffn = cfg.encoder_ffn_dim;
        let f3 = cfg.num_mel_bins.div_ceil(8);
        let conv_w = [
            dev.device_buffer_from_slice(&next_bf16(dh * 9, 0.04))?,
            dev.device_buffer_from_slice(&next_bf16(dh * dh * 9, 0.02))?,
            dev.device_buffer_from_slice(&next_bf16(dh * dh * 9, 0.02))?,
        ];
        let conv_b = [
            dev.device_buffer_from_slice(&zeros_bf16(dh))?,
            dev.device_buffer_from_slice(&zeros_bf16(dh))?,
            dev.device_buffer_from_slice(&zeros_bf16(dh))?,
        ];
        let conv_out = SharedLinearWeight::from_bf16_bytes(
            dev,
            &next_bf16(dm * dh * f3, 0.02),
            dm,
            dh * f3,
            qbits,
            true,
        )?;

        let mut layers = Vec::with_capacity(cfg.encoder_layers);
        for _ in 0..cfg.encoder_layers {
            layers.push(AuTLayerWeights {
                ln1_w: dev.device_buffer_from_slice(&ones_bf16(dm))?,
                ln1_b: dev.device_buffer_from_slice(&zeros_bf16(dm))?,
                qkv_w: SharedLinearWeight::from_bf16_bytes(
                    dev,
                    &next_bf16(3 * dm * dm, 0.02),
                    3 * dm,
                    dm,
                    qbits,
                    true,
                )?,
                qkv_b: dev.device_buffer_from_slice(&zeros_bf16(3 * dm))?,
                out_w: SharedLinearWeight::from_bf16_bytes(
                    dev,
                    &next_bf16(dm * dm, 0.02),
                    dm,
                    dm,
                    qbits,
                    true,
                )?,
                out_b: dev.device_buffer_from_slice(&zeros_bf16(dm))?,
                ln2_w: dev.device_buffer_from_slice(&ones_bf16(dm))?,
                ln2_b: dev.device_buffer_from_slice(&zeros_bf16(dm))?,
                fc1_w: SharedLinearWeight::from_bf16_bytes(
                    dev,
                    &next_bf16(ffn * dm, 0.02),
                    ffn,
                    dm,
                    qbits,
                    true,
                )?,
                fc1_b: dev.device_buffer_from_slice(&zeros_bf16(ffn))?,
                fc2_w: SharedLinearWeight::from_bf16_bytes(
                    dev,
                    &next_bf16(dm * ffn, 0.02),
                    dm,
                    ffn,
                    qbits,
                    true,
                )?,
                fc2_b: dev.device_buffer_from_slice(&zeros_bf16(dm))?,
            });
        }

        let final_ln_w = dev.device_buffer_from_slice(&ones_bf16(dm))?;
        let final_ln_b = dev.device_buffer_from_slice(&zeros_bf16(dm))?;
        let proj1_w = SharedLinearWeight::from_bf16_bytes(
            dev,
            &next_bf16(cfg.adapter_hidden_dim * dm, 0.02),
            cfg.adapter_hidden_dim,
            dm,
            qbits,
            true,
        )?;
        let proj1_b = dev.device_buffer_from_slice(&zeros_bf16(cfg.adapter_hidden_dim))?;
        let proj2_w = SharedLinearWeight::from_bf16_bytes(
            dev,
            &next_bf16(cfg.adapter_output_dim * cfg.adapter_hidden_dim, 0.02),
            cfg.adapter_output_dim,
            cfg.adapter_hidden_dim,
            qbits,
            true,
        )?;
        let proj2_b = dev.device_buffer_from_slice(&zeros_bf16(cfg.adapter_output_dim))?;

        let steps = (cfg.n_window * 2).div_ceil(8);
        let pos_emb = build_sinusoidal_pos_bf16(steps, dm);
        Ok(Self {
            cfg,
            conv_w,
            conv_b,
            conv_out,
            layers,
            final_ln_w,
            final_ln_b,
            proj1_w,
            proj1_b,
            proj2_w,
            proj2_b,
            pos_emb,
        })
    }

    /// Total GPU memory footprint in bytes.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        let mut total = self.conv_out.memory_bytes()
            + self.proj1_w.memory_bytes()
            + self.proj2_w.memory_bytes();
        for c in &self.conv_w {
            total += c.len_bytes();
        }
        for l in &self.layers {
            total += l.qkv_w.memory_bytes()
                + l.out_w.memory_bytes()
                + l.fc1_w.memory_bytes()
                + l.fc2_w.memory_bytes();
        }
        total
    }
}

/// Transposes a PyTorch OIHW `[c_out, c_in, kh, kw]` BF16 Conv2d kernel into OHWI
/// `[c_out, kh, kw, c_in]` required by `SharedAudioInferOps::im2col_3x3_s2_p1`.
#[must_use]
pub fn transpose_oihw_to_ohwi_bf16(
    oihw: &[u8],
    c_out: usize,
    c_in: usize,
    kh: usize,
    kw: usize,
) -> Vec<u8> {
    let mut ohwi = vec![0u8; c_out * kh * kw * c_in * 2];
    for co in 0..c_out {
        for ci in 0..c_in {
            for r in 0..kh {
                for c in 0..kw {
                    let src = (((co * c_in + ci) * kh + r) * kw + c) * 2;
                    let dst = (((co * kh + r) * kw + c) * c_in + ci) * 2;
                    ohwi[dst..dst + 2].copy_from_slice(&oihw[src..src + 2]);
                }
            }
        }
    }
    ohwi
}

fn build_sinusoidal_pos_bf16(steps: usize, d_model: usize) -> Vec<bf16> {
    let half = d_model / 2;
    let mut out = vec![bf16::ZERO; steps * d_model];
    let log_scale = -(10_000.0_f32.ln()) / ((half.saturating_sub(1)).max(1) as f32);
    for t in 0..steps {
        for i in 0..half {
            let freq = ((i as f32) * log_scale).exp();
            let ang = (t as f32) * freq;
            out[t * d_model + i] = bf16::from_f32(ang.sin());
            out[t * d_model + half + i] = bf16::from_f32(ang.cos());
        }
    }
    out
}

/// Per-session Left-8 CNN chunk history for streaming AuT encoding.
#[derive(Debug)]
pub struct AuTLeft8State {
    max_left_chunks: usize,
    history: VecDeque<Vec<u8>>, // each entry: 5 * d_model * 2 bytes (BF16)
    seen_chunks: usize,
}

impl AuTLeft8State {
    /// Creates an empty Left-8 streaming state (`max_left_chunks = 8`).
    #[must_use]
    pub fn new(max_left_chunks: usize) -> Self {
        Self {
            max_left_chunks,
            history: VecDeque::with_capacity(max_left_chunks + 1),
            seen_chunks: 0,
        }
    }

    /// Resets audio history between calls.
    pub fn reset(&mut self) {
        self.history.clear();
        self.seen_chunks = 0;
    }

    /// Number of 400 ms chunks encoded so far.
    #[must_use]
    pub const fn seen_chunks(&self) -> usize {
        self.seen_chunks
    }
}

/// Streaming GPU AuT Left-8 audio encoder executing 3xConv2d + 32L Transformer + 2L Projector.
pub struct AudioEncoder<B: Backend> {
    dev: Arc<B>,
    ops: Arc<Llada3Ops<B>>,
    weights: Arc<AudioEncoderWeights<B>>,
    mel: WhisperLogMel,
    // Pre-allocated scratch buffers (zero allocation in the 400ms hot path)
    mel_in: B::Buffer,
    col1: B::Buffer,
    c1_out: B::Buffer,
    col2: B::Buffer,
    c2_out: B::Buffer,
    col3: B::Buffer,
    c3_out: B::Buffer,
    reordered: B::Buffer,
    cnn_emb: B::Buffer,
    win_x: B::Buffer,
    win_norm: B::Buffer,
    win_qkv: B::Buffer,
    win_attn: B::Buffer,
    win_proj: B::Buffer,
    win_ffn: B::Buffer,
    proj_mid: B::Buffer,
    proj_out: B::Buffer,
}

impl<B: Backend> std::fmt::Debug for AudioEncoder<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AudioEncoder")
            .field("d_model", &self.weights.cfg.d_model)
            .field("layers", &self.weights.cfg.encoder_layers)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> AudioEncoder<B> {
    /// Creates a streaming AuT encoder with pre-allocated zero-churn GPU scratch buffers.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn new(
        dev: Arc<B>,
        ops: Arc<Llada3Ops<B>>,
        weights: impl Into<Arc<AudioEncoderWeights<B>>>,
        max_left_chunks: usize,
    ) -> Result<Self> {
        let weights = weights.into();
        let c = &weights.cfg;
        let mel_t = c.n_window * 2;
        let dh = c.downsample_hidden_size;
        let dm = c.d_model;
        let ffn = c.encoder_ffn_dim;
        let (h1, w1) = (c.num_mel_bins.div_ceil(2), mel_t.div_ceil(2));
        let (h2, w2) = (h1.div_ceil(2), w1.div_ceil(2));
        let (h3, w3) = (h2.div_ceil(2), w2.div_ceil(2));
        let max_win_toks = (max_left_chunks + 1) * 5;

        let alloc = |elems: usize| dev.alloc_zeroed_buffer((elems * 2).max(64), Placement::Device);
        let mel = WhisperLogMel::new(c.num_mel_bins);
        Ok(Self {
            mel_in: dev
                .alloc_zeroed_buffer((c.num_mel_bins * mel_t * 2).max(64), Placement::Host)?,
            col1: alloc(h1 * w1 * 9)?,
            c1_out: alloc(h1 * w1 * dh)?,
            col2: alloc(h2 * w2 * 9 * dh)?,
            c2_out: alloc(h2 * w2 * dh)?,
            col3: alloc(h3 * w3 * 9 * dh)?,
            c3_out: alloc(h3 * w3 * dh)?,
            reordered: alloc(w3 * h3 * dh)?,
            cnn_emb: dev.alloc_zeroed_buffer((w3 * dm * 2).max(64), Placement::Host)?,
            win_x: dev.alloc_zeroed_buffer((max_win_toks * dm * 2).max(64), Placement::Host)?,
            win_norm: alloc(max_win_toks * dm)?,
            win_qkv: alloc(max_win_toks * 3 * dm)?,
            win_attn: alloc(max_win_toks * dm)?,
            win_proj: alloc(max_win_toks * dm)?,
            win_ffn: alloc(max_win_toks * ffn)?,
            proj_mid: alloc(5 * c.adapter_hidden_dim)?,
            proj_out: dev
                .alloc_zeroed_buffer((5 * c.adapter_output_dim * 2).max(64), Placement::Host)?,
            dev,
            ops,
            weights,
            mel,
        })
    }

    /// Underlying weights reference.
    #[must_use]
    pub fn weights(&self) -> &AudioEncoderWeights<B> {
        &self.weights
    }

    /// Encodes one 400 ms (`6400`-sample) 16 kHz mono chunk with Left-8 sliding context, returning
    /// `[5, adapter_output_dim]` BF16 bytes ready to inject into the Thinker.
    ///
    /// # Errors
    ///
    /// Returns validation or GPU execution errors.
    pub fn encode_chunk_400ms(
        &mut self,
        pcm_16k: &[f32],
        state: &mut AuTLeft8State,
    ) -> Result<Vec<u8>> {
        let c = &self.weights.cfg;
        let mel_t = c.n_window * 2;
        let mel_f32 = self.mel.extract_chunk(pcm_16k, mel_t)?;

        // Upload mel [num_mel_bins, mel_t] as BF16
        let mut mel_bytes = Vec::with_capacity(mel_f32.len() * 2);
        for v in mel_f32 {
            mel_bytes.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        self.mel_in.write_slice(&mel_bytes)?;

        // Stage 1: 3x Conv2d(k=3, s=2, p=1) + GELU + conv_out -> 5 CNN embeddings
        let dh = c.downsample_hidden_size;
        let dm = c.d_model;
        let (h0, w0) = (c.num_mel_bins, mel_t);
        let (h1, w1) = (h0.div_ceil(2), w0.div_ceil(2));
        let (h2, w2) = (h1.div_ceil(2), w1.div_ceil(2));
        let (h3, w3) = (h2.div_ceil(2), w2.div_ceil(2));

        let mut batch = self.dev.begin_batch()?;
        // Conv1
        self.ops.audio.im2col_3x3_s2_p1(
            &mut batch,
            self.mel_in.view(),
            self.col1.view(),
            AudioInferIm2ColParams {
                b: 1,
                h_in: h0 as u32,
                w_in: w0 as u32,
                c_in: 1,
                h_out: h1 as u32,
                w_out: w1 as u32,
            },
        )?;
        batch.barrier()?;
        self.ops.audio.gemm_tiled(
            &mut batch,
            self.col1.view(),
            self.weights.conv_w[0].view(),
            self.weights.conv_b[0].view(),
            self.c1_out.view(),
            AudioInferGemmParams {
                m: (h1 * w1) as u32,
                n: dh as u32,
                k: 9,
                has_bias: 1,
                apply_gelu: 1,
                add_residual: 0,
            },
        )?;
        batch.barrier()?;
        // Conv2
        self.ops.audio.im2col_3x3_s2_p1(
            &mut batch,
            self.c1_out.view(),
            self.col2.view(),
            AudioInferIm2ColParams {
                b: 1,
                h_in: h1 as u32,
                w_in: w1 as u32,
                c_in: dh as u32,
                h_out: h2 as u32,
                w_out: w2 as u32,
            },
        )?;
        batch.barrier()?;
        self.ops.audio.gemm_tiled(
            &mut batch,
            self.col2.view(),
            self.weights.conv_w[1].view(),
            self.weights.conv_b[1].view(),
            self.c2_out.view(),
            AudioInferGemmParams {
                m: (h2 * w2) as u32,
                n: dh as u32,
                k: (dh * 9) as u32,
                has_bias: 1,
                apply_gelu: 1,
                add_residual: 0,
            },
        )?;
        batch.barrier()?;
        // Conv3
        self.ops.audio.im2col_3x3_s2_p1(
            &mut batch,
            self.c2_out.view(),
            self.col3.view(),
            AudioInferIm2ColParams {
                b: 1,
                h_in: h2 as u32,
                w_in: w2 as u32,
                c_in: dh as u32,
                h_out: h3 as u32,
                w_out: w3 as u32,
            },
        )?;
        batch.barrier()?;
        self.ops.audio.gemm_tiled(
            &mut batch,
            self.col3.view(),
            self.weights.conv_w[2].view(),
            self.weights.conv_b[2].view(),
            self.c3_out.view(),
            AudioInferGemmParams {
                m: (h3 * w3) as u32,
                n: dh as u32,
                k: (dh * 9) as u32,
                has_bias: 1,
                apply_gelu: 1,
                add_residual: 0,
            },
        )?;
        batch.barrier()?;
        self.ops.audio.conv_reorder(
            &mut batch,
            self.c3_out.view(),
            self.reordered.view(),
            AudioInferConvReorderParams {
                b: 1,
                f: h3 as u32,
                t: w3 as u32,
                c: dh as u32,
            },
        )?;
        batch.barrier()?;
        self.ops.linear_weight(
            &mut batch,
            &self.weights.conv_out,
            self.reordered.view(),
            self.cnn_emb.view(),
            w3,
        )?;
        batch.commit_and_wait()?;

        // Extract first 5 CNN embeddings and add sinusoidal positional embeddings
        let mut current_bytes = vec![0u8; 5 * dm * 2];
        let raw_cnn = self.cnn_emb.to_vec::<u8>()?;
        for i in 0..(5 * dm) {
            let v = bf16::from_le_bytes([raw_cnn[2 * i], raw_cnn[2 * i + 1]]).to_f32()
                + self.weights.pos_emb[i].to_f32();
            let b = bf16::from_f32(v).to_le_bytes();
            current_bytes[2 * i] = b[0];
            current_bytes[2 * i + 1] = b[1];
        }

        // Stage 2: Assemble Left-8 window [<=45, d_model] -> 32L Transformer -> 2L Projector (last
        // 5)
        let total_chunks = state.history.len() + 1;
        let win_toks = total_chunks * 5;
        let mut win_bytes = Vec::with_capacity(win_toks * dm * 2);
        for prev in &state.history {
            win_bytes.extend_from_slice(prev);
        }
        win_bytes.extend_from_slice(&current_bytes);
        self.win_x.write_slice(&win_bytes)?;

        let head_dim = dm / c.encoder_attention_heads;
        let mut batch = self.dev.begin_batch()?;
        for layer in &self.weights.layers {
            self.ops.audio.layer_norm(
                &mut batch,
                self.win_x.view(),
                layer.ln1_w.view(),
                layer.ln1_b.view(),
                self.win_norm.view(),
                AudioInferNormParams {
                    m: win_toks as u32,
                    d: dm as u32,
                    eps: 1e-5,
                },
            )?;
            batch.barrier()?;
            self.ops.linear_weight(
                &mut batch,
                &layer.qkv_w,
                self.win_norm.view(),
                self.win_qkv.view(),
                win_toks,
            )?;
            batch.barrier()?;
            self.ops.audio.add_bias_act(
                &mut batch,
                self.win_qkv.view(),
                layer.qkv_b.view(),
                self.win_qkv.view(),
                AudioInferBiasActParams {
                    m: win_toks as u32,
                    n: (3 * dm) as u32,
                    mode: 0,
                },
            )?;
            batch.barrier()?;
            self.ops.audio.windowed_mha(
                &mut batch,
                self.win_qkv.view(),
                self.win_attn.view(),
                AudioInferWindowedMhaParams {
                    seq_len: win_toks as u32,
                    n_heads: c.encoder_attention_heads as u32,
                    head_dim: head_dim as u32,
                    win_size: win_toks as u32,
                    scale: (head_dim as f32).sqrt().recip(),
                },
            )?;
            batch.barrier()?;
            self.ops.linear_weight(
                &mut batch,
                &layer.out_w,
                self.win_attn.view(),
                self.win_proj.view(),
                win_toks,
            )?;
            batch.barrier()?;
            self.ops.audio.add_bias_act(
                &mut batch,
                self.win_x.view(),
                layer.out_b.view(),
                self.win_proj.view(),
                AudioInferBiasActParams {
                    m: win_toks as u32,
                    n: dm as u32,
                    mode: 2,
                },
            )?;
            batch.barrier()?;

            self.ops.audio.layer_norm(
                &mut batch,
                self.win_x.view(),
                layer.ln2_w.view(),
                layer.ln2_b.view(),
                self.win_norm.view(),
                AudioInferNormParams {
                    m: win_toks as u32,
                    d: dm as u32,
                    eps: 1e-5,
                },
            )?;
            batch.barrier()?;
            self.ops.linear_weight(
                &mut batch,
                &layer.fc1_w,
                self.win_norm.view(),
                self.win_ffn.view(),
                win_toks,
            )?;
            batch.barrier()?;
            self.ops.audio.add_bias_act(
                &mut batch,
                self.win_ffn.view(),
                layer.fc1_b.view(),
                self.win_ffn.view(),
                AudioInferBiasActParams {
                    m: win_toks as u32,
                    n: c.encoder_ffn_dim as u32,
                    mode: 1,
                },
            )?;
            batch.barrier()?;
            self.ops.linear_weight(
                &mut batch,
                &layer.fc2_w,
                self.win_ffn.view(),
                self.win_proj.view(),
                win_toks,
            )?;
            batch.barrier()?;
            self.ops.audio.add_bias_act(
                &mut batch,
                self.win_x.view(),
                layer.fc2_b.view(),
                self.win_proj.view(),
                AudioInferBiasActParams {
                    m: win_toks as u32,
                    n: dm as u32,
                    mode: 2,
                },
            )?;
            batch.barrier()?;
        }

        // Final LayerNorm + Multimodal Projector on the last 5 tokens only
        let tail_offset = (win_toks - 5) * dm * 2;
        self.ops.audio.layer_norm(
            &mut batch,
            self.win_x.slice(tail_offset, 5 * dm * 2)?,
            self.weights.final_ln_w.view(),
            self.weights.final_ln_b.view(),
            self.win_norm.slice(0, 5 * dm * 2)?,
            AudioInferNormParams {
                m: 5,
                d: dm as u32,
                eps: 1e-5,
            },
        )?;
        batch.barrier()?;
        self.ops.linear_weight(
            &mut batch,
            &self.weights.proj1_w,
            self.win_norm.slice(0, 5 * dm * 2)?,
            self.proj_mid.view(),
            5,
        )?;
        batch.barrier()?;
        self.ops.audio.add_bias_act(
            &mut batch,
            self.proj_mid.view(),
            self.weights.proj1_b.view(),
            self.proj_mid.view(),
            AudioInferBiasActParams {
                m: 5,
                n: c.adapter_hidden_dim as u32,
                mode: 1,
            },
        )?;
        batch.barrier()?;
        self.ops.linear_weight(
            &mut batch,
            &self.weights.proj2_w,
            self.proj_mid.view(),
            self.proj_out.view(),
            5,
        )?;
        batch.barrier()?;
        self.ops.audio.add_bias_act(
            &mut batch,
            self.proj_out.view(),
            self.weights.proj2_b.view(),
            self.proj_out.view(),
            AudioInferBiasActParams {
                m: 5,
                n: c.adapter_output_dim as u32,
                mode: 0,
            },
        )?;
        batch.commit_and_wait()?;

        // Commit ring buffer update only after GPU succeeds
        if state.history.len() == state.max_left_chunks && state.max_left_chunks > 0 {
            state.history.pop_front();
        }
        if state.max_left_chunks > 0 {
            state.history.push_back(current_bytes);
        }
        state.seen_chunks += 1;

        let out = self.proj_out.to_vec::<u8>()?;
        Ok(out[..5 * c.adapter_output_dim * 2].to_vec())
    }
}

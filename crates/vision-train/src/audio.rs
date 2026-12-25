//! Audio & Speech Training Recipes (`CtcAsrModel`, Multi-Resolution Differentiable STFT Loss,
//! and `VocoderGenerator` + `WaveDiscriminator` alternating GAN training) (`clade:DES-497`,
//! M4-PR2).
#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use tensa_autograd::{Conv1dConfig, Variable, conv1d_gelu_btc, stft_diff};
use tensa_nn::{Conv1d, ConvTranspose1d, Linear, Module, Parameter, TransformerBlock, join_prefix};
use tensa_optim::{Optimizer, ctc_loss, gan_hinge_d_loss, gan_hinge_g_loss, l1_loss};
use tensa_tensor::{Device, PrimBackend, Tensor};

use crate::error::Result;

// ================================================================================================
// 1. CTC ASR Encoder Model (Conv1d front-end + Bidirectional Transformer + exact CTC loss)
// ================================================================================================

/// End-to-end Automatic Speech Recognition encoder trained with exact log-space [`ctc_loss`].
#[derive(Debug, Clone)]
pub struct CtcAsrModel<B: PrimBackend> {
    /// Strided 1D convolutional acoustic front-end (`[B, mel_bins, T] -> [B, d_model, T']`).
    pub conv_front: Conv1d<B>,
    /// Bidirectional acoustic Transformer encoder block.
    pub encoder: TransformerBlock<B>,
    /// Per-frame vocabulary readout head (`[B, T', vocab_size]`).
    pub ctc_head: Linear<B>,
}

impl<B: PrimBackend> CtcAsrModel<B> {
    /// Creates a [`CtcAsrModel`].
    ///
    /// # Errors
    /// Propagates allocation errors.
    pub fn new(
        dev: &Device<B>,
        mel_bins: usize,
        d_model: usize,
        num_heads: usize,
        vocab_size: usize,
    ) -> Result<Self> {
        let conv_cfg = Conv1dConfig {
            stride: 2,
            padding: 1,
            dilation: 1,
            groups: 1,
        };
        Ok(Self {
            conv_front: Conv1d::new(dev, mel_bins, d_model, 3, conv_cfg, true)?,
            encoder: TransformerBlock::new(dev, d_model, num_heads, num_heads, d_model * 2, 1e-5)?,
            ctc_head: Linear::new(dev, d_model, vocab_size, true)?,
        })
    }

    /// Forward pass returning per-frame CTC logits `[B, T', vocab_size]`.
    ///
    /// # Errors
    /// Propagates execution errors.
    pub fn forward(&self, mel: &Variable<B>) -> Result<Variable<B>> {
        let b_var = self.conv_front.bias.as_ref().map(Parameter::var);
        let h = conv1d_gelu_btc(
            mel,
            &self.conv_front.weight.var(),
            b_var.as_ref(),
            self.conv_front.cfg,
        )?;
        let enc = self.encoder.forward(&h, false)?;
        Ok(self.ctc_head.forward(&enc)?)
    }

    /// Computes exact log-space CTC loss against target token sequences.
    ///
    /// # Errors
    /// Propagates forward/CTC errors.
    pub fn ctc_loss(
        &self,
        mel: &Variable<B>,
        targets: &[&[usize]],
        blank_id: usize,
    ) -> Result<Variable<B>> {
        let logits = self.forward(mel)?;
        Ok(ctc_loss(&logits, targets, blank_id)?)
    }
}

impl<B: PrimBackend> Module<B> for CtcAsrModel<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.conv_front
            .named_parameters(&join_prefix(prefix, "conv_front"), out);
        self.encoder
            .named_parameters(&join_prefix(prefix, "encoder"), out);
        self.ctc_head
            .named_parameters(&join_prefix(prefix, "ctc_head"), out);
    }
}

// ================================================================================================
// 2. Multi-Resolution Differentiable STFT Loss + Neural Vocoder GAN
// ================================================================================================

/// Multi-Resolution Differentiable STFT Loss (Yamamoto et al., Parallel WaveGAN / HiFi-GAN):
/// sums spectral magnitude L1 + log-magnitude L1 across multiple `(n_fft, hop_length)` scales
/// using [`stft_diff`].
///
/// - `pred_wav`: `[B, L]`
/// - `target_wav`: `[B, L]`
///
/// # Errors
/// Propagates STFT/execution errors.
pub fn multi_resolution_stft_loss<B: PrimBackend>(
    pred_wav: &Variable<B>,
    target_wav: &Variable<B>,
    resolutions: &[(usize, usize)],
) -> Result<Variable<B>> {
    let mut total: Option<Variable<B>> = None;
    for &(n_fft, hop) in resolutions {
        let p_spec = stft_diff(pred_wav, n_fft, hop, None)?;
        let t_spec = stft_diff(target_wav, n_fft, hop, None)?;
        let p_mag = p_spec
            .square()?
            .sum_dim(-1, false)?
            .add_scalar(1e-6)?
            .sqrt()?;
        let t_mag = t_spec
            .square()?
            .sum_dim(-1, false)?
            .add_scalar(1e-6)?
            .sqrt()?;

        let mag_l1 = l1_loss(&p_mag, &t_mag)?;
        let log_l1 = l1_loss(&p_mag.log()?, &t_mag.log()?)?;
        let scale_loss = mag_l1.add(&log_l1)?;
        total = Some(match total {
            Some(acc) => acc.add(&scale_loss)?,
            None => scale_loss,
        });
    }
    let count = resolutions.len().max(1) as f32;
    match total {
        Some(acc) => Ok(acc.div_scalar(count)?),
        None => Ok(Variable::constant(Tensor::zeros(
            pred_wav.device(),
            [],
            tensa_core::DType::F32,
        )?)),
    }
}

/// HiFi-GAN-style ConvTranspose1d Neural Audio Vocoder Generator (`[B, mel_bins, T] -> [B, L]`).
#[derive(Debug, Clone)]
pub struct VocoderGenerator<B: PrimBackend> {
    /// Input feature projection.
    pub in_conv: Conv1d<B>,
    /// Upsampling transposed convolution (`stride = upsample_factor`).
    pub up_conv: ConvTranspose1d<B>,
    /// Output waveform projection (`1` channel).
    pub out_conv: Conv1d<B>,
}

impl<B: PrimBackend> VocoderGenerator<B> {
    /// Creates a [`VocoderGenerator`] upsampling acoustic frames by `upsample_factor`.
    ///
    /// # Errors
    /// Propagates allocation errors.
    pub fn new(
        dev: &Device<B>,
        in_channels: usize,
        hidden_channels: usize,
        upsample_factor: usize,
    ) -> Result<Self> {
        let cfg3 = Conv1dConfig {
            stride: 1,
            padding: 1,
            dilation: 1,
            groups: 1,
        };
        let up_cfg = Conv1dConfig {
            stride: upsample_factor,
            padding: 0,
            dilation: 1,
            groups: 1,
        };
        Ok(Self {
            in_conv: Conv1d::new(dev, in_channels, hidden_channels, 3, cfg3, true)?,
            up_conv: ConvTranspose1d::new(
                dev,
                hidden_channels,
                hidden_channels,
                upsample_factor,
                up_cfg,
                0,
                true,
            )?,
            out_conv: Conv1d::new(dev, hidden_channels, 1, 3, cfg3, true)?,
        })
    }

    /// Generates raw 1D waveforms `[B, L]` from `[B, in_channels, T]`.
    ///
    /// # Errors
    /// Propagates execution errors.
    pub fn forward(&self, cond: &Variable<B>) -> Result<Variable<B>> {
        let h = self.in_conv.forward(cond)?.leaky_relu(0.1)?;
        let up = self.up_conv.forward(&h)?.leaky_relu(0.1)?;
        Ok(self.out_conv.forward(&up)?.tanh()?.squeeze(Some(1))?)
    }
}

impl<B: PrimBackend> Module<B> for VocoderGenerator<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.in_conv
            .named_parameters(&join_prefix(prefix, "in_conv"), out);
        self.up_conv
            .named_parameters(&join_prefix(prefix, "up_conv"), out);
        self.out_conv
            .named_parameters(&join_prefix(prefix, "out_conv"), out);
    }
}

/// 1D Convolutional Waveform Discriminator for Vocoder GAN training.
#[derive(Debug, Clone)]
pub struct WaveDiscriminator<B: PrimBackend> {
    /// First downsampling conv.
    pub conv1: Conv1d<B>,
    /// Second downsampling conv.
    pub conv2: Conv1d<B>,
    /// Score readout conv.
    pub head: Conv1d<B>,
}

impl<B: PrimBackend> WaveDiscriminator<B> {
    /// Creates a [`WaveDiscriminator`].
    ///
    /// # Errors
    /// Propagates allocation errors.
    pub fn new(dev: &Device<B>, hidden_channels: usize) -> Result<Self> {
        let cfg = Conv1dConfig {
            stride: 2,
            padding: 1,
            dilation: 1,
            groups: 1,
        };
        Ok(Self {
            conv1: Conv1d::new(dev, 1, hidden_channels, 5, cfg, true)?,
            conv2: Conv1d::new(dev, hidden_channels, hidden_channels * 2, 5, cfg, true)?,
            head: Conv1d::new(
                dev,
                hidden_channels * 2,
                1,
                1,
                Conv1dConfig::default(),
                true,
            )?,
        })
    }

    /// Forward pass (`wav: [B, L]` -> `[B, 1, L']` real/fake logits).
    ///
    /// # Errors
    /// Propagates execution errors.
    pub fn forward(&self, wav: &Variable<B>) -> Result<Variable<B>> {
        let x = wav.unsqueeze(1)?;
        let h1 = self.conv1.forward(&x)?.leaky_relu(0.2)?;
        let h2 = self.conv2.forward(&h1)?.leaky_relu(0.2)?;
        Ok(self.head.forward(&h2)?)
    }
}

impl<B: PrimBackend> Module<B> for WaveDiscriminator<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.conv1
            .named_parameters(&join_prefix(prefix, "conv1"), out);
        self.conv2
            .named_parameters(&join_prefix(prefix, "conv2"), out);
        self.head
            .named_parameters(&join_prefix(prefix, "head"), out);
    }
}

/// Metrics returned by one alternating Vocoder GAN step.
#[derive(Debug, Clone, Copy)]
pub struct VocoderGanStepStats {
    /// Waveform Discriminator Hinge loss.
    pub d_loss: f32,
    /// Multi-Resolution STFT spectral loss.
    pub stft_loss: f32,
    /// Combined Generator (STFT + Adversarial) loss.
    pub g_loss: f32,
}

/// Executes one alternating **Waveform Discriminator -> Vocoder Generator (Multi-Res STFT + GAN)**
/// step.
///
/// # Errors
/// Propagates forward/backward/optimizer errors.
#[allow(clippy::too_many_arguments)]
pub fn vocoder_gan_alternating_step<B, OG, OD>(
    generator: &VocoderGenerator<B>,
    discriminator: &WaveDiscriminator<B>,
    opt_g: &mut OG,
    opt_d: &mut OD,
    cond_mel: &Tensor<B>,
    target_wav: &Tensor<B>,
    stft_resolutions: &[(usize, usize)],
    adv_weight: f32,
) -> Result<VocoderGanStepStats>
where
    B: PrimBackend,
    OG: Optimizer<B>,
    OD: Optimizer<B>,
{
    let cond_v = Variable::constant(cond_mel.clone());
    let real_v = Variable::constant(target_wav.clone());

    // Phase 1: Discriminator update
    opt_d.zero_grad();
    let fake_for_d = generator.forward(&cond_v)?.detach();
    let d_loss = gan_hinge_d_loss(
        &discriminator.forward(&real_v)?,
        &discriminator.forward(&fake_for_d)?,
    )?;
    let d_val = d_loss.data().item_f32()?;
    d_loss.backward()?;
    opt_d.step()?;

    // Phase 2: Generator update (Multi-Resolution STFT + GAN Hinge)
    opt_g.zero_grad();
    let pred_wav = generator.forward(&cond_v)?;
    let stft = multi_resolution_stft_loss(&pred_wav, &real_v, stft_resolutions)?;
    let stft_val = stft.data().item_f32()?;
    let g_adv = gan_hinge_g_loss(&discriminator.forward(&pred_wav)?)?.mul_scalar(adv_weight)?;
    let g_loss = stft.add(&g_adv)?;
    let g_val = g_loss.data().item_f32()?;
    g_loss.backward()?;
    opt_g.step()?;
    opt_d.zero_grad();

    Ok(VocoderGanStepStats {
        d_loss: d_val,
        stft_loss: stft_val,
        g_loss: g_val,
    })
}

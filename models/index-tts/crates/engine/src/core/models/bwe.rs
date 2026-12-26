//! `LavaSR` v2 bandwidth extension: native 22.05 kHz speech to 48 kHz.
//!
//! The vocoder's output stops at 11.025 kHz. The extender (a 14 M-parameter Vocos GAN,
//! Apache-2.0, `YatharthS/LavaSR` `enhancer_v2`) re-synthesizes the full band from a log-Mel
//! view of the upsampled signal, then a spectral crossover around [`CROSSOVER_HZ`] keeps the
//! original audio below it and takes only the generated band above it, so timbre and timing are
//! untouched.
//!
//! Spectral transforms run on the CPU (`realfft`); the network runs on native Apple Metal.

use std::{fmt, path::Path, sync::Arc};

use realfft::{ComplexToReal, RealFftPlanner, RealToComplex, num_complex::Complex32};

use crate::{
    core::{
        config::{DEFAULT_SAMPLE_RATE, HIFI_SAMPLE_RATE},
        dsp::resample_sinc_hann,
        error::{IndexTtsError, Result},
        models::{
            CoreMetal, FilteredWeights, ModelWeightKind, SafeTensorsLoader,
            convnext::ConvNeXtBlock, metal::metal_err,
        },
    },
    metal_runtime::{MetalBuffer, ScratchArena, ops::UnaryAct},
};

/// STFT size (`2048`).
pub const BWE_N_FFT: usize = 2_048;
/// STFT hop (`512`).
pub const BWE_HOP: usize = 512;
/// Mel bands (`80`).
pub const BWE_MELS: usize = 80;
/// Backbone width (`512`).
pub const BWE_DIM: usize = 512;
/// `ConvNeXt` intermediate width (`1536`).
pub const BWE_INTERMEDIATE: usize = 1_536;
/// `ConvNeXt` blocks (`8`).
pub const BWE_LAYERS: usize = 8;
/// Frequency bins of the one-sided spectrum (`1025`).
pub const BWE_BINS: usize = BWE_N_FFT / 2 + 1;
/// Centre of the crossover between the original and the generated band.
pub const CROSSOVER_HZ: f32 = 10_000.0;
/// Width of the smoothstep crossover band centred on [`CROSSOVER_HZ`].
pub const CROSSOVER_WIDTH_HZ: f32 = 1_000.0;

/// "Same" padding on each side: `(n_fft - hop) / 2`.
const PAD: usize = (BWE_N_FFT - BWE_HOP) / 2;
const NORM_EPS: f32 = 1e-6;
/// Magnitude ceiling of the predicted spectrum.
const MAGNITUDE_CEIL: f32 = 1e3;

/// The `LavaSR` v2 bandwidth extender running on native Apple Metal.
#[derive(Clone)]
pub struct BandwidthExtender {
    rt: Arc<CoreMetal>,
    /// Transposed mel basis `[80, 1025]` for `magnitude[T, 1025] @ mel_basis_t^T`.
    mel_basis_t: Arc<MetalBuffer>,
    embed_weight: Arc<MetalBuffer>,
    embed_bias: Arc<MetalBuffer>,
    norm_weight: Arc<MetalBuffer>,
    norm_bias: Arc<MetalBuffer>,
    blocks: Vec<ConvNeXtBlock>,
    final_norm_weight: Arc<MetalBuffer>,
    final_norm_bias: Arc<MetalBuffer>,
    out_weight: Arc<MetalBuffer>,
    out_bias: Arc<MetalBuffer>,
    analysis_window: Vec<f32>,
    synthesis_window: Vec<f32>,
    forward_fft: Arc<dyn RealToComplex<f32>>,
    inverse_fft: Arc<dyn ComplexToReal<f32>>,
}

impl fmt::Debug for BandwidthExtender {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BandwidthExtender")
            .field("layers", &self.blocks.len())
            .finish_non_exhaustive()
    }
}

impl BandwidthExtender {
    /// Builds the extender from filtered `enhancer_v2` weights.
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError::WeightLoad`] if a tensor is missing or mis-shaped.
    pub fn from_weights(weights: &FilteredWeights) -> Result<Self> {
        let rt = CoreMetal::shared()?;
        let tensor = |name: &str, shape: &[usize]| weights.tensor_metal_shaped(name, shape, &rt);

        // Pre-transpose mel_basis [1025, 80] -> [80, 1025] once at load time.
        let mel_fb = weights
            .tensors
            .get("feature_extractor.mel_spec.mel_scale.fb")
            .ok_or_else(|| {
                IndexTtsError::weight_load(
                    "feature_extractor.mel_spec.mel_scale.fb",
                    "missing required parameter tensor",
                )
            })?;
        if mel_fb.shape != [BWE_BINS, BWE_MELS] {
            return Err(IndexTtsError::weight_load(
                "feature_extractor.mel_spec.mel_scale.fb",
                format!("expected [{BWE_BINS}, {BWE_MELS}], got {:?}", mel_fb.shape),
            ));
        }
        let mel_fb_vals = mel_fb.as_f32()?;
        let mut mel_t = vec![0.0_f32; BWE_MELS * BWE_BINS];
        for bin in 0..BWE_BINS {
            for m in 0..BWE_MELS {
                if let Some(&v) = mel_fb_vals.get(bin * BWE_MELS + m)
                    && let Some(slot) = mel_t.get_mut(m * BWE_BINS + bin)
                {
                    *slot = v;
                }
            }
        }
        let mel_basis_t = Arc::new(rt.ctx.buffer_from_slice(&mel_t).map_err(metal_err)?);

        let blocks = (0..BWE_LAYERS)
            .map(|i| {
                ConvNeXtBlock::from_weights(
                    weights,
                    &format!("backbone.convnext.{i}"),
                    BWE_DIM,
                    BWE_INTERMEDIATE,
                    &rt,
                )
            })
            .collect::<Result<Vec<_>>>()?;

        let window = |name: &str| -> Result<Vec<f32>> {
            let t = weights
                .tensors
                .get(name)
                .ok_or_else(|| IndexTtsError::weight_load(name, "missing window tensor"))?;
            if t.shape != [BWE_N_FFT] {
                return Err(IndexTtsError::weight_load(
                    name,
                    format!("expected [{BWE_N_FFT}], got {:?}", t.shape),
                ));
            }
            Ok(t.as_f32()?.to_vec())
        };

        let mut planner = RealFftPlanner::<f32>::new();
        Ok(Self {
            mel_basis_t,
            embed_weight: tensor("backbone.embed.weight", &[BWE_DIM, 7, BWE_MELS])?,
            embed_bias: tensor("backbone.embed.bias", &[BWE_DIM])?,
            norm_weight: tensor("backbone.norm.weight", &[BWE_DIM])?,
            norm_bias: tensor("backbone.norm.bias", &[BWE_DIM])?,
            blocks,
            final_norm_weight: tensor("backbone.final_layer_norm.weight", &[BWE_DIM])?,
            final_norm_bias: tensor("backbone.final_layer_norm.bias", &[BWE_DIM])?,
            out_weight: tensor("head.out.weight", &[2 * BWE_BINS, BWE_DIM])?,
            out_bias: tensor("head.out.bias", &[2 * BWE_BINS])?,
            analysis_window: window("feature_extractor.mel_spec.spectrogram.window")?,
            synthesis_window: window("head.istft.window")?,
            forward_fft: planner.plan_fft_forward(BWE_N_FFT),
            inverse_fft: planner.plan_fft_inverse(BWE_N_FFT),
            rt,
        })
    }

    /// Loads the extender from an `enhancer_v2/model.safetensors` file.
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError`] if the file cannot be read or fails validation.
    pub fn load_from_path(path: impl AsRef<Path>) -> Result<Self> {
        let weights = SafeTensorsLoader::load_from_path(ModelWeightKind::BandwidthExtender, path)?;
        Self::from_weights(&weights)
    }

    /// Extends native 22.05 kHz audio (`[-1, 1]` floats) to 48 kHz.
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError::Dsp`] for transform failures or [`IndexTtsError::Mlx`] if GPU
    /// execution fails.
    pub fn extend(&self, audio_22k: &[f32]) -> Result<Vec<f32>> {
        let upsampled = resample_sinc_hann(audio_22k, DEFAULT_SAMPLE_RATE, HIFI_SAMPLE_RATE)?;
        if upsampled.len() <= PAD + BWE_HOP {
            return Ok(upsampled);
        }
        let (frames, magnitudes) = self.magnitudes(&upsampled)?;
        let (real, imag) = self.predict_spectrum(frames, &magnitudes)?;
        let generated = self.overlap_add(frames, &real, &imag)?;
        crossover(&generated, &upsampled)
    }

    /// `|STFT|` with "same" reflect padding: `[frames, 1025]` row-major.
    fn magnitudes(&self, audio: &[f32]) -> Result<(usize, Vec<f32>)> {
        let padded = reflect_pad(audio, PAD);
        let frames = (padded.len() - BWE_N_FFT) / BWE_HOP + 1;
        let mut input = self.forward_fft.make_input_vec();
        let mut spectrum = self.forward_fft.make_output_vec();
        let mut magnitudes = Vec::with_capacity(frames * BWE_BINS);
        for t in 0..frames {
            let frame = padded
                .get(t * BWE_HOP..t * BWE_HOP + BWE_N_FFT)
                .unwrap_or_default();
            for ((slot, &sample), &w) in input.iter_mut().zip(frame).zip(&self.analysis_window) {
                *slot = sample * w;
            }
            self.forward_fft
                .process(&mut input, &mut spectrum)
                .map_err(|err| dsp_error(&err))?;
            magnitudes.extend(spectrum.iter().map(|bin| bin.norm()));
        }
        Ok((frames, magnitudes))
    }

    /// Runs the Vocos `ConvNeXt` network in a single native Metal `CommandBatch`.
    fn predict_spectrum(&self, frames: usize, magnitudes: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
        let mag_buf = self
            .rt
            .ctx
            .buffer_from_slice(magnitudes)
            .map_err(metal_err)?;
        // Scratch budget: mel + ping/pong + ConvNeXt temps + head out + real + imag.
        let arena_bytes = (frames * (BWE_MELS + 4 * BWE_DIM + BWE_INTERMEDIATE + 4 * BWE_BINS) * 4)
            .saturating_add(16 * 1024);
        let arena = ScratchArena::new(&self.rt.ctx, arena_bytes).map_err(metal_err)?;
        let mel = arena.alloc_f32(frames * BWE_MELS)?;
        let h_a = arena.alloc_f32(frames * BWE_DIM)?;
        let h_b = arena.alloc_f32(frames * BWE_DIM)?;
        let head_out = arena.alloc_f32(frames * 2 * BWE_BINS)?;
        let out_real = arena.alloc_f32(frames * BWE_BINS)?;
        let out_imag = arena.alloc_f32(frames * BWE_BINS)?;

        let batch = self.rt.ctx.begin_batch().map_err(metal_err)?;
        // 1. Mel projection + safe_log(1e-5)
        self.rt.ops.matmul_f32(
            &batch,
            mag_buf.as_slice(),
            self.mel_basis_t.as_slice(),
            None,
            mel,
            frames,
            BWE_BINS,
            BWE_MELS,
        );
        self.rt
            .ops
            .unary_act_f32(&batch, mel, mel, frames * BWE_MELS, UnaryAct::SafeLog);

        // 2. Embed Conv1d(k=7, pad=3) + LayerNorm
        self.rt.audio.conv1d_f32(
            &batch,
            mel,
            self.embed_weight.as_slice(),
            Some(self.embed_bias.as_slice()),
            h_a,
            1,
            frames,
            frames,
            BWE_MELS,
            BWE_DIM,
            7,
            1,
            1,
            3,
            1,
        );
        self.rt.ops.layernorm_f32(
            &batch,
            h_a,
            Some(self.norm_weight.as_slice()),
            Some(self.norm_bias.as_slice()),
            h_b,
            frames,
            BWE_DIM,
            NORM_EPS,
        );

        // 3. 8x ConvNeXt blocks ping-ponging between h_b and h_a
        let mut cur_is_b = true;
        for block in &self.blocks {
            let (src, dst) = if cur_is_b { (h_b, h_a) } else { (h_a, h_b) };
            block.encode(&self.rt, &batch, &arena, src, dst, 1, frames)?;
            cur_is_b = !cur_is_b;
        }
        let (final_src, final_dst) = if cur_is_b { (h_b, h_a) } else { (h_a, h_b) };

        // 4. Final LayerNorm + head Linear + fused exp/cos/sin spectrum head
        self.rt.ops.layernorm_f32(
            &batch,
            final_src,
            Some(self.final_norm_weight.as_slice()),
            Some(self.final_norm_bias.as_slice()),
            final_dst,
            frames,
            BWE_DIM,
            NORM_EPS,
        );
        self.rt.ops.matmul_f32(
            &batch,
            final_dst,
            self.out_weight.as_slice(),
            Some(self.out_bias.as_slice()),
            head_out,
            frames,
            BWE_DIM,
            2 * BWE_BINS,
        );
        self.rt.audio.bwe_spec_head_f32(
            &batch,
            head_out,
            out_real,
            out_imag,
            frames,
            BWE_BINS,
            MAGNITUDE_CEIL,
        );

        batch.commit_and_wait().map_err(metal_err)?;
        Ok((
            out_real.read_vec(frames * BWE_BINS).map_err(metal_err)?,
            out_imag.read_vec(frames * BWE_BINS).map_err(metal_err)?,
        ))
    }

    /// Inverse STFT with "same" padding: windowed overlap-add normalized by the squared-window
    /// envelope, trimmed by [`PAD`] on both sides (`frames * hop` samples).
    #[allow(clippy::cast_precision_loss)]
    fn overlap_add(&self, frames: usize, real: &[f32], imag: &[f32]) -> Result<Vec<f32>> {
        let total = (frames - 1) * BWE_HOP + BWE_N_FFT;
        let mut signal = vec![0.0_f32; total];
        let mut envelope = vec![0.0_f32; total];
        let mut spectrum = self.inverse_fft.make_input_vec();
        let mut frame = self.inverse_fft.make_output_vec();
        let scale = 1.0 / BWE_N_FFT as f32;
        for t in 0..frames {
            let row = t * BWE_BINS..(t + 1) * BWE_BINS;
            let (re, im) = (
                real.get(row.clone()).unwrap_or_default(),
                imag.get(row).unwrap_or_default(),
            );
            for (bin, (&r, &i)) in spectrum.iter_mut().zip(re.iter().zip(im)) {
                *bin = Complex32::new(r, i);
            }
            if let Some(dc) = spectrum.first_mut() {
                dc.im = 0.0;
            }
            if let Some(nyquist) = spectrum.last_mut() {
                nyquist.im = 0.0;
            }
            self.inverse_fft
                .process(&mut spectrum, &mut frame)
                .map_err(|err| dsp_error(&err))?;
            let at = t * BWE_HOP;
            let out = signal.get_mut(at..at + BWE_N_FFT).unwrap_or_default();
            let env = envelope.get_mut(at..at + BWE_N_FFT).unwrap_or_default();
            for (((o, e), &x), &w) in out
                .iter_mut()
                .zip(env)
                .zip(&frame)
                .zip(&self.synthesis_window)
            {
                *o += x * scale * w;
                *e += w * w;
            }
        }
        Ok(signal
            .get(PAD..total - PAD)
            .unwrap_or_default()
            .iter()
            .zip(envelope.get(PAD..total - PAD).unwrap_or_default())
            .map(|(&x, &e)| if e > 1e-11 { x / e } else { 0.0 })
            .collect())
    }
}

/// Keeps `original` below [`CROSSOVER_HZ`] and `generated` above it, with a smoothstep blend
/// across [`CROSSOVER_WIDTH_HZ`].
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn crossover(generated: &[f32], original: &[f32]) -> Result<Vec<f32>> {
    let n = generated.len().min(original.len());
    if n < 2 {
        return Ok(original.to_vec());
    }
    let mut planner = RealFftPlanner::<f32>::new();
    let forward = planner.plan_fft_forward(n);
    let inverse = planner.plan_fft_inverse(n);
    let spectrum_of = |signal: &[f32]| -> Result<Vec<Complex32>> {
        let mut input = signal.get(..n).unwrap_or_default().to_vec();
        let mut spectrum = forward.make_output_vec();
        forward
            .process(&mut input, &mut spectrum)
            .map_err(|err| dsp_error(&err))?;
        Ok(spectrum)
    };
    let high = spectrum_of(generated)?;
    let mut merged = spectrum_of(original)?;
    let bins = merged.len();
    let hz_per_bin = HIFI_SAMPLE_RATE as f32 / n as f32;
    let lo = (CROSSOVER_HZ - CROSSOVER_WIDTH_HZ / 2.0) / hz_per_bin;
    let hi = (CROSSOVER_HZ + CROSSOVER_WIDTH_HZ / 2.0) / hz_per_bin;
    for (k, (low, &gen_bin)) in merged.iter_mut().zip(&high).enumerate().take(bins) {
        let x = ((k as f32 - lo) / (hi - lo)).clamp(0.0, 1.0);
        let weight = x * x * (3.0 - 2.0 * x);
        *low += (gen_bin - *low) * weight;
    }
    if let Some(dc) = merged.first_mut() {
        dc.im = 0.0;
    }
    if n.is_multiple_of(2)
        && let Some(nyquist) = merged.last_mut()
    {
        nyquist.im = 0.0;
    }
    let mut output = inverse.make_output_vec();
    inverse
        .process(&mut merged, &mut output)
        .map_err(|err| dsp_error(&err))?;
    let scale = 1.0 / n as f32;
    let mut out: Vec<f32> = output.into_iter().map(|x| x * scale).collect();
    out.extend_from_slice(original.get(n..).unwrap_or_default());
    Ok(out)
}

/// `numpy.pad(mode="reflect")`: mirrors around the edge samples without repeating them.
fn reflect_pad(audio: &[f32], pad: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(audio.len() + 2 * pad);
    out.extend((1..=pad).rev().filter_map(|i| audio.get(i)));
    out.extend_from_slice(audio);
    let last = audio.len().saturating_sub(1);
    out.extend((1..=pad).filter_map(|i| last.checked_sub(i).and_then(|j| audio.get(j))));
    out
}

fn dsp_error(err: &impl fmt::Display) -> IndexTtsError {
    IndexTtsError::Dsp {
        message: format!("bandwidth extension FFT failed: {err}"),
    }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::PI;

    use realfft::{RealFftPlanner, num_complex::Complex32};

    use super::{
        BWE_HOP, BWE_N_FFT, BandwidthExtender, CROSSOVER_HZ, CROSSOVER_WIDTH_HZ, PAD, crossover,
        dsp_error, reflect_pad,
    };
    use crate::core::{
        config::{DEFAULT_SAMPLE_RATE, HIFI_SAMPLE_RATE},
        dsp::resample_sinc_hann,
        error::Result,
        models::resolve_hifi_weights,
    };

    fn spectrum(signal: &[f32]) -> Result<Vec<Complex32>> {
        let mut input = signal.to_vec();
        let fft = RealFftPlanner::<f32>::new().plan_fft_forward(input.len());
        let mut out = fft.make_output_vec();
        fft.process(&mut input, &mut out)
            .map_err(|err| dsp_error(&err))?;
        Ok(out)
    }

    #[allow(clippy::cast_precision_loss)]
    fn band_energy(signal: &[f32], lo: f32, hi: f32) -> f32 {
        let mut input = signal.to_vec();
        let fft = RealFftPlanner::<f32>::new().plan_fft_forward(input.len());
        let mut spectrum = fft.make_output_vec();
        if fft.process(&mut input, &mut spectrum).is_err() {
            return f32::NAN;
        }
        let hz = HIFI_SAMPLE_RATE as f32 / signal.len() as f32;
        spectrum
            .iter()
            .enumerate()
            .filter(|(k, _)| (lo..hi).contains(&(*k as f32 * hz)))
            .map(|(_, bin)| bin.norm_sqr())
            .sum()
    }

    #[test]
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    fn test_should_extend_bandwidth_preserving_length_and_low_band() -> Result<()> {
        let Ok(path) = resolve_hifi_weights() else {
            return Ok(());
        };
        let bwe = BandwidthExtender::load_from_path(path)?;
        let audio: Vec<f32> = (0..DEFAULT_SAMPLE_RATE)
            .map(|i| {
                let t = i as f32 / DEFAULT_SAMPLE_RATE as f32;
                (1..60)
                    .map(|h| (2.0 * PI * 140.0 * h as f32 * t).sin() * 0.3 / h as f32)
                    .sum()
            })
            .collect();
        let extended = bwe.extend(&audio)?;
        let upsampled = resample_sinc_hann(&audio, DEFAULT_SAMPLE_RATE, HIFI_SAMPLE_RATE)?;
        assert_eq!(extended.len(), upsampled.len());
        let frames = (upsampled.len() + 2 * PAD - BWE_N_FFT) / BWE_HOP + 1;
        let span = frames * BWE_HOP;
        let ours = spectrum(extended.get(..span).unwrap_or_default())?;
        let original = spectrum(upsampled.get(..span).unwrap_or_default())?;
        let below = ((CROSSOVER_HZ - CROSSOVER_WIDTH_HZ / 2.0) / HIFI_SAMPLE_RATE as f32
            * span as f32) as usize;
        let changed: f32 = ours
            .iter()
            .zip(&original)
            .take(below)
            .map(|(a, b)| (a - b).norm_sqr())
            .sum();
        let total: f32 = original.iter().take(below).map(Complex32::norm_sqr).sum();
        assert!(
            changed / total < 1e-9,
            "low band changed by {:e} (relative energy)",
            changed / total
        );
        let generated = band_energy(&extended, 11_000.0, 24_000.0);
        assert!(generated > band_energy(&upsampled, 11_000.0, 24_000.0) * 10.0);
        assert!(extended.iter().all(|x| x.is_finite() && x.abs() <= 1.5));
        Ok(())
    }

    #[test]
    fn test_should_reflect_without_repeating_edges() {
        assert_eq!(
            reflect_pad(&[1.0, 2.0, 3.0, 4.0], 2),
            vec![3.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0, 2.0]
        );
    }

    #[test]
    fn test_should_keep_low_band_of_original_and_high_band_of_generated() {
        let n = 48_000;
        #[allow(clippy::cast_precision_loss)]
        let tone = |hz: f32| -> Vec<f32> {
            (0..n)
                .map(|i| (2.0 * PI * hz * i as f32 / 48_000.0).sin())
                .collect()
        };
        let low = tone(1_000.0);
        let high = tone(15_000.0);
        let generated: Vec<f32> = low.iter().zip(&high).map(|(l, h)| -0.5 * l + h).collect();
        let merged = crossover(&generated, &low).unwrap_or_default();
        let expected: Vec<f32> = low.iter().zip(&high).map(|(l, h)| l + h).collect();
        let max_err = merged
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err < 1e-2,
            "max error {max_err} (crossover {CROSSOVER_HZ} Hz)"
        );
    }
}

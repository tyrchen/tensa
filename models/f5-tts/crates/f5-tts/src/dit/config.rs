//! Configuration, Mel extraction, reference prompt, profiling, and ODE schedule utilities for
//! [`super::F5DiT`].

use std::f32::consts::PI;

use serde::{Deserialize, Serialize};
use tensa_audio_train::{Result, VOCOS_NMELS, Vocos24k};
use tensa_tensor::{PrimBackend, Tensor};

#[cfg(doc)]
use super::F5DiT;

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

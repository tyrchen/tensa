//! Shared test helpers for `tensa-index-tts` integration test binaries.

#![forbid(unsafe_code)]
#![allow(
    dead_code,
    missing_docs,
    missing_debug_implementations,
    clippy::disallowed_methods,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

#[cfg(any(target_os = "macos", feature = "cuda"))]
pub mod cpu_ref;
#[cfg(any(target_os = "macos", feature = "cuda"))]
pub mod metal;

use std::{collections::HashMap, f32::consts::TAU, num::NonZeroUsize, path::Path, sync::OnceLock};

use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64_STANDARD};
use half::{bf16, f16};
use safetensors::{Dtype, tensor::TensorView};
use secrecy::SecretString;
use tensa_index_tts::{
    core::{
        EmoAlpha, RepetitionPenalty, SamplingParams, SpeakerContext, SpeakerSource,
        SynthesisRequest, SynthesisText, Temperature, TopK, TopP, VoiceId, VoiceMetadata,
        frontend::{Frontend, TextNormalizer, TiktokenTokenizer},
        voice::{CONDS_DIM, CONDS_FRAMES, PROMPT_CONDITION_DIM, REF_MEL_BINS, STYLE_DIM},
    },
    director::{Director, DirectorConfig, DirectorError, ReadingStyle, plan_utterances},
};

pub type TestResult = Result<(), Box<dyn std::error::Error>>;

pub fn lcg_f32(len: usize, mut s: u64, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|_| {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (((s >> 33) as f32) / (u32::MAX as f32 / 2.0) - 1.0) * scale
        })
        .collect()
}

pub fn pseudo_f32(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut x = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (((x >> 40) as f32) / ((1_u32 << 24) as f32) * 2.0 - 1.0) * scale
        })
        .collect()
}

pub fn pseudo_bf16_bits(len: usize, seed: u64, scale: f32) -> Vec<u16> {
    to_bf16_bits(&pseudo_f32(len, seed, scale))
}

pub fn pseudo_f16_bits(len: usize, seed: u64, scale: f32) -> Vec<u16> {
    to_f16_bits(&pseudo_f32(len, seed, scale))
}

pub fn to_bf16_bits(v: &[f32]) -> Vec<u16> {
    v.iter().map(|&x| bf16::from_f32(x).to_bits()).collect()
}

pub fn from_bf16_bits(v: &[u16]) -> Vec<f32> {
    v.iter().map(|&b| bf16::from_bits(b).to_f32()).collect()
}

pub fn to_f16_bits(v: &[f32]) -> Vec<u16> {
    v.iter().map(|&x| f16::from_f32(x).to_bits()).collect()
}

pub fn to_f16_vec(v: &[f32]) -> Vec<f16> {
    v.iter().map(|&x| f16::from_f32(x)).collect()
}

pub fn from_f16_vec(v: &[f16]) -> Vec<f32> {
    v.iter().map(|&x| x.to_f32()).collect()
}

pub fn f32_to_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

pub fn u16_to_bytes(vals: &[u16]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

pub fn bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

pub fn bytes_to_u16(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c))
        .collect()
}

pub fn bytes_to_u32(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect()
}

pub fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

fn assert_close_iter(got: impl ExactSizeIterator<Item = f64>, want: &[f64], tol: f64, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: len mismatch");
    let (mut max_d, mut worst, mut worst_g) = (0.0_f64, 0_usize, 0.0_f64);
    for (i, (g, &w)) in got.zip(want.iter()).enumerate() {
        assert!(g.is_finite(), "{label}: non-finite at {i}: {g}");
        let d = (g - w).abs();
        if d > max_d {
            (max_d, worst, worst_g) = (d, i, g);
        }
    }
    assert!(
        max_d <= tol,
        "{label}: max_diff={max_d:.5} > tol={tol:.5} at {worst} (got={worst_g} want={})",
        want[worst]
    );
}

pub fn assert_f32_close(got: &[f32], want: &[f64], tol: f64, label: &str) {
    assert_close_iter(got.iter().map(|&v| f64::from(v)), want, tol, label);
}

pub fn assert_bf16_close(got: &[u16], want: &[f64], tol: f64, label: &str) {
    assert_close_iter(
        got.iter().map(|&b| f64::from(bf16::from_bits(b).to_f32())),
        want,
        tol,
        label,
    );
}

pub fn assert_f32_bit_exact(got: &[f32], want: &[f32], label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: len mismatch");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert_eq!(
            g.to_bits(),
            w.to_bits(),
            "{label}: bit mismatch at {i}: got={g} want={w}"
        );
    }
}

pub fn assert_u16_bit_exact(got: &[u16], want: &[u16], label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: len mismatch");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert_eq!(
            g, w,
            "{label}: bit mismatch at {i}: got=0x{g:04X} want=0x{w:04X}"
        );
    }
}

pub fn sigmoid_f64(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

pub fn mish_f64(x: f64) -> f64 {
    let sp = if x > 20.0 { x } else { (1.0 + x.exp()).ln() };
    x * sp.clamp(-20.0, 20.0).tanh()
}

pub fn erf_as_f64(x: f64) -> f64 {
    let (sign, ax) = (if x < 0.0 { -1.0 } else { 1.0 }, x.abs());
    if ax >= 6.0 {
        return sign;
    }
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let poly = ((((1.061_405_429 * t - 1.453_152_027) * t + 1.421_413_741) * t - 0.284_496_736)
        * t
        + 0.254_829_592)
        * t;
    sign * (1.0 - poly * (-ax * ax).exp())
}

pub fn synth_sine(sr: u32, freq_hz: f32, secs: f32, amp: f32) -> Vec<f32> {
    let n = (sr as f32 * secs).round() as usize;
    (0..n)
        .map(|i| (TAU * freq_hz * i as f32 / sr as f32).sin() * amp)
        .collect()
}

pub fn rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
    (sum_sq / samples.len() as f64).sqrt() as f32
}

pub fn build_byte_level_vocab(rank_offset: u32, extra_merges: &[(&[u8], u32)]) -> String {
    let mut lines = String::with_capacity(4096);
    for b in 0_u8..=255_u8 {
        lines.push_str(&format!(
            "{} {}\n",
            BASE64_STANDARD.encode([b]),
            u32::from(b) + rank_offset
        ));
    }
    for &(bytes, rank) in extra_merges {
        lines.push_str(&format!("{} {rank}\n", BASE64_STANDARD.encode(bytes)));
    }
    lines
}

pub fn shared_tokenizer() -> Result<&'static TiktokenTokenizer, Box<dyn std::error::Error>> {
    static TOK: OnceLock<Result<TiktokenTokenizer, String>> = OnceLock::new();
    TOK.get_or_init(|| {
        TiktokenTokenizer::from_vocab_str(&build_byte_level_vocab(2, &[]))
            .map_err(|e| e.to_string())
    })
    .as_ref()
    .map_err(|m| m.clone().into())
}

pub fn shared_frontend(
    use_normalization: bool,
    cap: usize,
) -> Result<Frontend, Box<dyn std::error::Error>> {
    Ok(Frontend::new(
        shared_tokenizer()?.clone(),
        TextNormalizer::new(true),
        cap,
        use_normalization,
    ))
}

pub fn make_speaker_context(
    frames: usize,
    seed_val: f32,
) -> Result<SpeakerContext, Box<dyn std::error::Error>> {
    let p = NonZeroUsize::new(frames).ok_or("frames must be non-zero")?;
    let conds: Vec<f32> = (0..CONDS_FRAMES * CONDS_DIM)
        .map(|i| {
            if i < CONDS_DIM {
                seed_val + i as f32 * 1e-4
            } else {
                0.0
            }
        })
        .collect();
    let prompt: Vec<f32> = (0..frames * PROMPT_CONDITION_DIM)
        .map(|i| seed_val * 0.5 + (i % 17) as f32 * 0.01)
        .collect();
    let mel: Vec<f32> = (0..REF_MEL_BINS * frames)
        .map(|i| -4.0 + (i % 13) as f32 * 0.05)
        .collect();
    let style: Vec<f32> = (0..STYLE_DIM)
        .map(|i| seed_val * 0.2 + (i % 11) as f32 * 0.02)
        .collect();
    Ok(SpeakerContext::new(
        conds,
        prompt,
        mel,
        style,
        p,
        VoiceMetadata::new("a".repeat(64), EmoAlpha::new(0.85)?),
    )?)
}

pub fn default_speaker_meta(version: &str) -> HashMap<String, String> {
    HashMap::from([
        ("format_version".to_owned(), version.to_owned()),
        (
            "model_id".to_owned(),
            "yunfengwang/IndexTTS-2.5-mlx".to_owned(),
        ),
        ("source_audio_blake3".to_owned(), "0".repeat(64)),
        ("emo_alpha".to_owned(), "1.0".to_owned()),
    ])
}

/// Serializes a 4-frame synthetic `.itts_voice` safetensors payload, allowing targeted
/// corruption/overrides on any tensor shape, dtype, data, or metadata.
pub struct SpeakerStSpec {
    pub conds: (Vec<usize>, Vec<u8>),
    pub prompt: (Vec<usize>, Vec<u8>),
    pub mel: (Vec<usize>, Vec<u8>),
    pub style: Option<(Dtype, Vec<usize>, Vec<u8>)>,
    pub meta: Option<HashMap<String, String>>,
}

impl Default for SpeakerStSpec {
    fn default() -> Self {
        Self {
            conds: (
                vec![1, CONDS_FRAMES, CONDS_DIM],
                vec![0; CONDS_FRAMES * CONDS_DIM * 4],
            ),
            prompt: (
                vec![1, 4, PROMPT_CONDITION_DIM],
                vec![0; 4 * PROMPT_CONDITION_DIM * 4],
            ),
            mel: (vec![1, REF_MEL_BINS, 4], vec![0; REF_MEL_BINS * 4 * 4]),
            style: Some((Dtype::F32, vec![1, STYLE_DIM], vec![0; STYLE_DIM * 4])),
            meta: None,
        }
    }
}

impl SpeakerStSpec {
    pub fn serialize(self) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
        let mut tensors = vec![
            (
                "conds",
                TensorView::new(Dtype::F32, self.conds.0, &self.conds.1)?,
            ),
            (
                "prompt_condition",
                TensorView::new(Dtype::F32, self.prompt.0, &self.prompt.1)?,
            ),
            (
                "ref_mel",
                TensorView::new(Dtype::F32, self.mel.0, &self.mel.1)?,
            ),
        ];
        if let Some((dt, sh, ref data)) = self.style {
            tensors.push(("style", TensorView::new(dt, sh, data)?));
        }
        Ok(safetensors::serialize(tensors, self.meta)?)
    }
}

pub fn base_director_request(
    voice_id: &str,
    script: &str,
) -> Result<SynthesisRequest, Box<dyn std::error::Error>> {
    Ok(SynthesisRequest::builder()
        .text(SynthesisText::new(script)?)
        .speaker(SpeakerSource::VoiceId(VoiceId::new(voice_id)?))
        .build())
}

pub fn offline_director() -> Result<Director, Box<dyn std::error::Error>> {
    Ok(Director::new(
        DirectorConfig::default(),
        SecretString::from("sk-offline-test"),
    )?)
}

pub fn assert_director_plans_err(voice_id: &str, scripts: &[&str], pause_ms: u32) -> TestResult {
    for &bad in scripts {
        assert!(
            plan_utterances(&base_director_request(voice_id, bad)?, pause_ms).is_err(),
            "expected plan_utterances rejection for {bad:?}"
        );
    }
    Ok(())
}

pub fn assert_director_plans_invalid(
    voice_id: &str,
    scripts: &[&str],
    pause_ms: u32,
) -> TestResult {
    for &bad in scripts {
        assert!(
            matches!(
                plan_utterances(&base_director_request(voice_id, bad)?, pause_ms),
                Err(DirectorError::Invalid(_))
            ),
            "expected DirectorError::Invalid for {bad:?}"
        );
    }
    Ok(())
}

pub fn sampling_params(
    top_k: u32,
    top_p: f32,
    temp: f32,
) -> Result<SamplingParams, Box<dyn std::error::Error>> {
    Ok(SamplingParams::builder()
        .greedy(false)
        .top_k(TopK::new(top_k)?)
        .top_p(TopP::new(top_p)?)
        .temperature(Temperature::new(temp)?)
        .repetition_penalty(RepetitionPenalty::new(1.0)?)
        .build())
}

pub fn assert_director_fmt_err(
    voice_id: &str,
    prefix: &str,
    suffix: &str,
    vals: &[&str],
    pause_ms: u32,
) -> TestResult {
    for &v in vals {
        let script = format!("{prefix}{v}{suffix}");
        assert!(
            plan_utterances(&base_director_request(voice_id, &script)?, pause_ms).is_err(),
            "expected plan_utterances rejection for {script:?}"
        );
    }
    Ok(())
}

pub async fn assert_direct_units_invalid(
    director: &Director,
    cases: &[(&[&str], ReadingStyle, Option<&str>)],
) {
    for &(units, style, brief) in cases {
        assert!(
            matches!(
                director.direct_units(units, style, brief).await,
                Err(DirectorError::Invalid(_))
            ),
            "expected Invalid for direct_units(len={}, brief={brief:?})",
            units.len()
        );
    }
}

pub async fn assert_director_yaml_err(
    dir: &Path,
    cases: &[(&str, &str)],
    require_invalid: bool,
) -> TestResult {
    for &(name, body) in cases {
        let path = dir.join(name);
        std::fs::write(&path, body)?;
        let res = DirectorConfig::from_yaml_file(&path).await;
        if require_invalid {
            assert!(
                matches!(res, Err(DirectorError::Invalid(_))),
                "expected DirectorError::Invalid for {name} ({body:?})"
            );
        } else {
            assert!(res.is_err(), "expected config rejection for {name}");
        }
    }
    Ok(())
}

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use tensa_ops::TrainBackend;
use tensa_tensor::{Device, PrimBackend, Tensor};
use tokenizers::Tokenizer;

use super::{
    map_t,
    mel::{WHISPER_SAMPLE_RATE, extract_asr_mel_tensor},
    spec::AutAsrModelSpec,
    tokenizer::load_asr_tokenizer_from_dir,
};
use crate::error::{LmTrainError, Result};

const MAX_ASR_JSONL_BYTES: u64 = 128 * 1024 * 1024;
const MAX_WAV_BYTES: u64 = 128 * 1024 * 1024;
const TARGET_SAMPLE_RATE: usize = WHISPER_SAMPLE_RATE;

/// One audio-transcript pair loaded from an ASR training JSONL file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AsrPairExample {
    /// Resolved path to the audio waveform (`.wav`).
    pub audio_path: PathBuf,
    /// Target ground-truth transcript (may be empty when `skip_kd == true` for silence rejection).
    pub text: String,
    /// Optional language tag.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    /// Optional conditioning prompt / domain hint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
    /// When `true`, teacher KL distillation is masked out for this record while CE still trains
    /// (e.g., silence / anti-echo targets).
    #[serde(default)]
    pub skip_kd: bool,
}

#[derive(Debug, Deserialize)]
struct RawAsrPairRow {
    audio: String,
    #[serde(default)]
    text: String,
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default, alias = "skipKd")]
    skip_kd: bool,
    #[serde(default, alias = "klMask")]
    kl_mask: Option<bool>,
}

/// Loads and validates `{"audio": "...", "text": "..."}` JSONL rows, resolving relative audio paths
/// against the JSONL file's parent directory.
///
/// Supports optional `"skip_kd": true` (or `"kl_mask": false`) so silence/anti-echo records can
/// train CE with empty transcript while skipping teacher KL.
///
/// # Errors
/// Returns [`LmTrainError::InvalidInput`] if the file is oversized, empty, or contains malformed
/// rows.
#[allow(clippy::disallowed_methods)]
pub fn load_asr_pairs_jsonl(path: &Path) -> Result<Vec<AsrPairExample>> {
    let meta = std::fs::metadata(path)?;
    if meta.len() > MAX_ASR_JSONL_BYTES {
        return Err(LmTrainError::InvalidInput(format!(
            "ASR JSONL `{}` exceeds {MAX_ASR_JSONL_BYTES} bytes",
            path.display()
        )));
    }
    let raw = std::fs::read_to_string(path)?;
    let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
    let mut pairs = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let row: RawAsrPairRow = serde_json::from_str(trimmed).map_err(|e| {
            LmTrainError::InvalidInput(format!(
                "invalid ASR JSONL at `{}` line {}: {e}",
                path.display(),
                idx + 1
            ))
        })?;
        let skip_kd = row.skip_kd || row.kl_mask == Some(false);
        if row.audio.trim().is_empty() || (!skip_kd && row.text.trim().is_empty()) {
            return Err(LmTrainError::InvalidInput(format!(
                "empty `audio` or `text` at `{}` line {}",
                path.display(),
                idx + 1
            )));
        }
        let p = PathBuf::from(row.audio.trim());
        let audio_path = if p.is_absolute() { p } else { base_dir.join(p) };
        pairs.push(AsrPairExample {
            audio_path,
            text: row.text,
            language: row.language,
            prompt: row.prompt,
            skip_kd,
        });
    }
    if pairs.is_empty() {
        return Err(LmTrainError::InvalidInput(format!(
            "ASR JSONL `{}` contains 0 examples",
            path.display()
        )));
    }
    Ok(pairs)
}

/// Reads a standard RIFF/WAVE file (16-bit signed PCM or 32-bit IEEE float, mono or multi-channel)
/// into mono `f32` samples resampled to `16 kHz`.
///
/// # Errors
/// Returns [`LmTrainError::InvalidInput`] on unsupported or truncated WAV data.
#[allow(clippy::disallowed_methods, clippy::cast_precision_loss)]
pub fn read_wav_mono_16k(path: &Path) -> Result<Vec<f32>> {
    let meta = std::fs::metadata(path)?;
    if meta.len() > MAX_WAV_BYTES {
        return Err(LmTrainError::InvalidInput(format!(
            "WAV `{}` exceeds {MAX_WAV_BYTES} bytes",
            path.display()
        )));
    }
    let bytes = std::fs::read(path)?;
    parse_wav_bytes_mono_16k(&bytes)
}

/// Parses RIFF/WAVE bytes into mono `f32` samples at `16 kHz`.
///
/// # Errors
/// Returns [`LmTrainError::InvalidInput`] on malformed or unsupported WAV headers.
#[allow(clippy::cast_precision_loss)]
pub fn parse_wav_bytes_mono_16k(bytes: &[u8]) -> Result<Vec<f32>> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(LmTrainError::InvalidInput(
            "invalid WAV header (expected RIFF/WAVE)".to_owned(),
        ));
    }
    let mut audio_format: Option<u16> = None;
    let mut channels: Option<u16> = None;
    let mut sample_rate: Option<u32> = None;
    let mut bits_per_sample: Option<u16> = None;
    let mut data_slice: Option<&[u8]> = None;

    let mut pos = 12_usize;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        pos += 8;
        let end = pos.saturating_add(size).min(bytes.len());
        let chunk = &bytes[pos..end];
        if id == b"fmt " && chunk.len() >= 16 {
            audio_format = Some(u16::from_le_bytes([chunk[0], chunk[1]]));
            channels = Some(u16::from_le_bytes([chunk[2], chunk[3]]));
            sample_rate = Some(u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]));
            bits_per_sample = Some(u16::from_le_bytes([chunk[14], chunk[15]]));
        } else if id == b"data" {
            data_slice = Some(chunk);
        }
        pos = end + (size % 2);
    }

    let fmt_code = audio_format
        .ok_or_else(|| LmTrainError::InvalidInput("WAV missing `fmt ` chunk".to_owned()))?;
    let ch = usize::from(
        channels
            .filter(|&c| c >= 1)
            .ok_or_else(|| LmTrainError::InvalidInput("WAV invalid channel count".to_owned()))?,
    );
    let sr = sample_rate
        .filter(|&s| s >= 1000)
        .ok_or_else(|| LmTrainError::InvalidInput("WAV invalid sample rate".to_owned()))?
        as usize;
    let bps = bits_per_sample
        .ok_or_else(|| LmTrainError::InvalidInput("WAV missing bits_per_sample".to_owned()))?;
    let pcm = data_slice
        .ok_or_else(|| LmTrainError::InvalidInput("WAV missing `data` chunk".to_owned()))?;

    let mut mono = Vec::new();
    match (fmt_code, bps) {
        (1, 16) => {
            let frame_bytes = ch * 2;
            let n_frames = pcm.len() / frame_bytes;
            mono.reserve(n_frames);
            for f in 0..n_frames {
                let mut sum = 0.0_f32;
                for c in 0..ch {
                    let off = f * frame_bytes + c * 2;
                    let s = i16::from_le_bytes([pcm[off], pcm[off + 1]]);
                    sum += f32::from(s) / 32_768.0;
                }
                mono.push(sum / (ch as f32));
            }
        }
        (3, 32) => {
            let frame_bytes = ch * 4;
            let n_frames = pcm.len() / frame_bytes;
            mono.reserve(n_frames);
            for f in 0..n_frames {
                let mut sum = 0.0_f32;
                for c in 0..ch {
                    let off = f * frame_bytes + c * 4;
                    let s =
                        f32::from_le_bytes([pcm[off], pcm[off + 1], pcm[off + 2], pcm[off + 3]]);
                    sum += s;
                }
                mono.push(sum / (ch as f32));
            }
        }
        _ => {
            return Err(LmTrainError::InvalidInput(format!(
                "unsupported WAV encoding format={fmt_code} bits={bps} (expected PCM16 or F32)"
            )));
        }
    }

    if mono.is_empty() {
        return Err(LmTrainError::InvalidInput(
            "WAV data chunk contains 0 audio samples".to_owned(),
        ));
    }

    if sr == TARGET_SAMPLE_RATE {
        return Ok(mono);
    }
    let out_len = ((mono.len() as f64) * (TARGET_SAMPLE_RATE as f64) / (sr as f64))
        .round()
        .max(1.0) as usize;
    let mut resampled = Vec::with_capacity(out_len);
    let ratio = (sr as f64) / (TARGET_SAMPLE_RATE as f64);
    for i in 0..out_len {
        let src_pos = (i as f64) * ratio;
        let idx0 = (src_pos.floor() as usize).min(mono.len() - 1);
        let idx1 = (idx0 + 1).min(mono.len() - 1);
        let frac = (src_pos - (idx0 as f64)) as f32;
        resampled.push(mono[idx0] * (1.0 - frac) + mono[idx1] * frac);
    }
    Ok(resampled)
}

/// Audio feature backing for an [`AutAsrSample`].
///
/// Keeps large datasets (`15,000+` clips) off GPU VRAM by lazily decoding WAV files and extracting
/// Whisper Log-Mel on CPU per micro-step, uploading only the active sample's `[1, 1, F, T]` tensor
/// to GPU.
#[derive(Debug)]
pub enum AutAsrAudioSource<B: PrimBackend> {
    /// Pre-materialized `[1, 1, num_mel_bins, T_mel]` device tensor.
    Tensor(Tensor<B>),
    /// Lazy WAV file decoded and transformed into Whisper Log-Mel on CPU per micro-step.
    WavPath {
        /// Resolved `.wav` path.
        path: PathBuf,
        /// Target mel filterbank bins (e.g. `128`).
        num_mel_bins: usize,
    },
    /// CPU-resident pre-extracted `[num_mel_bins, num_frames]` row-major `f32` Whisper Log-Mel,
    /// uploaded to device strictly for the active micro-step.
    CpuMel {
        /// Row-major `[num_mel_bins, num_frames]` log-mel data.
        data: Vec<f32>,
        /// Number of mel frequency bins.
        num_mel_bins: usize,
        /// Number of mel time frames.
        num_frames: usize,
    },
}

impl<B: PrimBackend> Clone for AutAsrAudioSource<B> {
    fn clone(&self) -> Self {
        match self {
            Self::Tensor(t) => Self::Tensor(t.clone()),
            Self::WavPath { path, num_mel_bins } => Self::WavPath {
                path: path.clone(),
                num_mel_bins: *num_mel_bins,
            },
            Self::CpuMel {
                data,
                num_mel_bins,
                num_frames,
            } => Self::CpuMel {
                data: data.clone(),
                num_mel_bins: *num_mel_bins,
                num_frames: *num_frames,
            },
        }
    }
}

/// Multimodal training sample for [`super::AutAsrTrainer`].
#[derive(Debug)]
pub struct AutAsrSample<B: PrimBackend> {
    /// Audio backing (pre-resident device tensor, CPU Mel, or lazy WAV path).
    pub audio: AutAsrAudioSource<B>,
    /// Supervised assistant response token IDs `[L_tgt]` (clamped `< vocab_size`).
    pub target_ids: Vec<u32>,
    /// Optional prompt token IDs placed immediately before the `<|audio_pad|>` span
    /// (e.g. `<|im_start|>system\n...<|im_end|>\n<|im_start|>user\n<|audio_start|>`). Empty uses
    /// the spec's default framing.
    pub prompt_prefix_ids: Vec<u32>,
    /// Optional prompt token IDs placed immediately after the `<|audio_pad|>` span and ending at
    /// the assistant boundary (e.g. `<|audio_end|><|im_end|>\n<|im_start|>assistant\n`).
    pub prompt_suffix_ids: Vec<u32>,
    /// When `true`, skips teacher KL divergence for this sample while still applying CE loss
    /// (used for silence / anti-echo records).
    pub skip_kd: bool,
}

impl<B: PrimBackend> Clone for AutAsrSample<B> {
    fn clone(&self) -> Self {
        Self {
            audio: self.audio.clone(),
            target_ids: self.target_ids.clone(),
            prompt_prefix_ids: self.prompt_prefix_ids.clone(),
            prompt_suffix_ids: self.prompt_suffix_ids.clone(),
            skip_kd: self.skip_kd,
        }
    }
}

impl<B: PrimBackend> AutAsrSample<B> {
    /// Constructs a training sample backed by an in-memory `[1, 1, F_mel, T_mel]` device tensor.
    #[must_use]
    pub const fn new(mel: Tensor<B>, target_ids: Vec<u32>) -> Self {
        Self {
            audio: AutAsrAudioSource::Tensor(mel),
            target_ids,
            prompt_prefix_ids: Vec::new(),
            prompt_suffix_ids: Vec::new(),
            skip_kd: false,
        }
    }

    /// Constructs a zero-VRAM lazy training sample backed by a `.wav` file path extracted on CPU
    /// per micro-step.
    #[must_use]
    pub const fn from_wav_path(path: PathBuf, num_mel_bins: usize, target_ids: Vec<u32>) -> Self {
        Self {
            audio: AutAsrAudioSource::WavPath { path, num_mel_bins },
            target_ids,
            prompt_prefix_ids: Vec::new(),
            prompt_suffix_ids: Vec::new(),
            skip_kd: false,
        }
    }

    /// Constructs a training sample backed by CPU-resident `[num_mel_bins, num_frames]` Whisper
    /// log-Mel data uploaded to device only during the active micro-step.
    #[must_use]
    pub const fn from_cpu_mel(
        data: Vec<f32>,
        num_mel_bins: usize,
        num_frames: usize,
        target_ids: Vec<u32>,
    ) -> Self {
        Self {
            audio: AutAsrAudioSource::CpuMel {
                data,
                num_mel_bins,
                num_frames,
            },
            target_ids,
            prompt_prefix_ids: Vec::new(),
            prompt_suffix_ids: Vec::new(),
            skip_kd: false,
        }
    }

    /// Marks this sample to skip teacher KL while preserving cross-entropy supervision.
    #[must_use]
    pub const fn with_skip_kd(mut self, skip_kd: bool) -> Self {
        self.skip_kd = skip_kd;
        self
    }

    /// Attaches explicit prompt prefix and suffix token IDs framing `<|audio_pad|>`.
    #[must_use]
    pub fn with_prompt_framing(mut self, prefix_ids: Vec<u32>, suffix_ids: Vec<u32>) -> Self {
        self.prompt_prefix_ids = prefix_ids;
        self.prompt_suffix_ids = suffix_ids;
        self
    }

    /// Returns `true` when this sample uses a lazy CPU-to-GPU audio source (`WavPath` or `CpuMel`)
    /// rather than holding a persistent device tensor.
    #[must_use]
    pub const fn is_lazy(&self) -> bool {
        !matches!(self.audio, AutAsrAudioSource::Tensor(_))
    }

    /// Materializes this sample's `[1, 1, num_mel_bins, T_mel]` Whisper Log-Mel tensor on `dev`.
    ///
    /// # Errors
    /// Propagates WAV I/O, Whisper Mel extraction, or device upload errors.
    pub fn materialize_mel(&self, dev: &Device<B>) -> Result<Tensor<B>> {
        match &self.audio {
            AutAsrAudioSource::Tensor(t) => Ok(t.clone()),
            AutAsrAudioSource::WavPath { path, num_mel_bins } => {
                let pcm = read_wav_mono_16k(path)?;
                extract_asr_mel_tensor(dev, &pcm, *num_mel_bins)
            }
            AutAsrAudioSource::CpuMel {
                data,
                num_mel_bins,
                num_frames,
            } => {
                Tensor::from_slice_f32(dev, data, [1, 1, *num_mel_bins, *num_frames]).map_err(map_t)
            }
        }
    }
}

/// Constructed full multimodal token sequence with exact causal shift indices for response-only
/// supervision.
#[derive(Debug, Clone)]
pub struct MultimodalSequence {
    /// Complete decoder input token IDs `[prefix..., audio_pad * audio_len, suffix...,
    /// response...]`.
    pub input_ids: Vec<u32>,
    /// Effective `<|audio_pad|>` placeholder token ID used inside `input_ids`.
    pub audio_token_id: u32,
    /// Starting index in `input_ids` where supervised assistant response tokens begin.
    pub response_start: usize,
    /// Starting logit index (`response_start - 1`) for causal shifted next-token prediction.
    pub pred_start: usize,
    /// Exact supervised assistant response targets (`input_ids[response_start..]`).
    pub response_targets: Vec<u32>,
}

/// Locates the first token index immediately after the last `<|im_start|>` + `assistant_marker`
/// sequence inside `full_ids` (used to verify assistant-only response masking).
#[must_use]
pub fn find_assistant_response_start(
    full_ids: &[u32],
    im_start_id: u32,
    assistant_marker_ids: &[u32],
) -> Option<usize> {
    let pat_len = 1 + assistant_marker_ids.len();
    if full_ids.len() <= pat_len {
        return None;
    }
    let mut found = None;
    for i in 0..=(full_ids.len() - pat_len) {
        if full_ids[i] == im_start_id && &full_ids[i + 1..i + pat_len] == assistant_marker_ids {
            found = Some(i + pat_len);
        }
    }
    found
}

/// Builds the full multimodal decoder sequence `[prefix, <|audio_pad|> * audio_len, suffix,
/// response]` and exact response-only shifted CE mask coordinates for `sample`.
///
/// # Errors
/// Returns [`LmTrainError::InvalidInput`] if `audio_len == 0` or `sample.target_ids` is empty.
pub fn build_multimodal_sequence<B: PrimBackend>(
    spec: &AutAsrModelSpec,
    sample: &AutAsrSample<B>,
    audio_len: usize,
) -> Result<MultimodalSequence> {
    if audio_len == 0 {
        return Err(LmTrainError::InvalidInput(
            "build_multimodal_sequence requires audio_len >= 1".to_owned(),
        ));
    }
    if sample.target_ids.is_empty() {
        return Err(LmTrainError::InvalidInput(
            "build_multimodal_sequence requires non-empty target_ids".to_owned(),
        ));
    }
    let max_id = (spec.llm_vocab_size - 1) as u32;
    let audio_tok = spec.audio_token_id.min(max_id);
    let clamp = |id: u32| -> u32 { id.min(max_id) };

    let prefix: Vec<u32> = if sample.prompt_prefix_ids.is_empty() {
        vec![
            clamp(spec.im_start_token_id),
            clamp(spec.audio_start_token_id),
        ]
    } else {
        sample
            .prompt_prefix_ids
            .iter()
            .copied()
            .map(clamp)
            .collect()
    };
    let suffix: Vec<u32> = if sample.prompt_suffix_ids.is_empty() {
        vec![
            clamp(spec.audio_end_token_id),
            clamp(spec.im_end_token_id),
            clamp(spec.im_start_token_id),
        ]
    } else {
        sample
            .prompt_suffix_ids
            .iter()
            .copied()
            .map(clamp)
            .collect()
    };
    let response: Vec<u32> = sample.target_ids.iter().copied().map(clamp).collect();

    let total_len = prefix.len() + audio_len + suffix.len() + response.len();
    let mut input_ids = Vec::with_capacity(total_len);
    input_ids.extend_from_slice(&prefix);
    input_ids.extend(std::iter::repeat_n(audio_tok, audio_len));
    input_ids.extend_from_slice(&suffix);
    let response_start = input_ids.len();
    input_ids.extend_from_slice(&response);

    let pred_start = response_start.checked_sub(1).ok_or_else(|| {
        LmTrainError::InvalidInput(
            "multimodal sequence requires at least 1 prefix/audio/suffix token before response"
                .to_owned(),
        )
    })?;

    Ok(MultimodalSequence {
        input_ids,
        audio_token_id: audio_tok,
        response_start,
        pred_start,
        response_targets: response,
    })
}

/// Formats the assistant response text matching `Qwen3-ASR` production inference:
/// - Silence / anti-echo records (`text` empty and `skip_kd == true`) -> `"language
///   None<asr_text>"`
/// - Records whose `text` already starts with `"language "` -> unchanged
/// - Records with non-empty `language` -> `"language {lang}<asr_text>{text}"`
/// - Otherwise -> `pair.text` as-is.
#[must_use]
pub fn format_asr_response_text(pair: &AsrPairExample) -> String {
    if pair.text.trim().is_empty() && pair.skip_kd {
        return "language None<asr_text>".to_owned();
    }
    if pair.text.starts_with("language ") {
        return pair.text.clone();
    }
    if let Some(lang) = pair
        .language
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return format!("language {lang}<asr_text>{}", pair.text);
    }
    pair.text.clone()
}

/// Tokenizes transcript text using an optional HuggingFace [`Tokenizer`], falling back cleanly to
/// deterministic UTF-8 byte token IDs modulo `vocab_size` when no tokenizer file is present.
#[must_use]
pub fn encode_asr_target_tokens(
    text: &str,
    tokenizer: Option<&Tokenizer>,
    vocab_size: usize,
) -> Vec<u32> {
    let v = vocab_size.max(2) as u32;
    if let Some(tok) = tokenizer
        && let Ok(enc) = tok.encode(text, false)
        && !enc.get_ids().is_empty()
    {
        return enc.get_ids().iter().map(|&id| id % v).collect();
    }
    let mut ids: Vec<u32> = text.bytes().map(|b| (u32::from(b) % (v - 1)) + 1).collect();
    if ids.is_empty() {
        ids.push(1);
    }
    ids
}

/// Builds ChatML-framed lazy multimodal samples for `pairs` using `model_dir` (`tokenizer.json` or
/// HuggingFace `vocab.json` + `merges.txt` + `tokenizer_config.json`), keeping audio off GPU VRAM
/// (`AutAsrAudioSource::WavPath`) so large datasets (`15,000+` clips) initialize instantaneously
/// with ~0 GPU memory overhead.
///
/// ChatML prefix always includes
/// `<|im_start|>system\n{sys_prompt}<|im_end|>\n<|im_start|>user\n<|audio_start|>` (even when
/// `sys_prompt` is empty) to match `Qwen3-ASR` production inference bit-for-bit.
///
/// # Errors
/// Returns [`LmTrainError::Config`] if tokenizer files exist in `model_dir` but fail to load, or
/// [`LmTrainError::InvalidInput`] if any audio file is missing or cannot be encoded.
#[allow(clippy::disallowed_methods)]
pub fn load_asr_samples_for_model_dir<B: PrimBackend + TrainBackend>(
    _dev: &Device<B>,
    pairs: &[AsrPairExample],
    spec: &AutAsrModelSpec,
    model_dir: Option<&Path>,
) -> Result<(Vec<AutAsrSample<B>>, usize)> {
    let tokenizer = match model_dir {
        Some(dir) => load_asr_tokenizer_from_dir(dir)?,
        None => None,
    };
    let max_id = (spec.llm_vocab_size - 1) as u32;
    let im_end = spec.im_end_token_id.min(max_id);
    let mut samples = Vec::with_capacity(pairs.len());
    let mut total_tokens = 0_usize;

    let cached_suffix_ids = if let Some(ref tok) = tokenizer {
        let suffix_str = "<|audio_end|><|im_end|>\n<|im_start|>assistant\n";
        let enc = tok.encode(suffix_str, false).map_err(|e| {
            LmTrainError::Config(format!("failed to tokenize ASR ChatML suffix: {e}"))
        })?;
        enc.get_ids().to_vec()
    } else {
        Vec::new()
    };

    for pair in pairs {
        if !pair.audio_path.is_file() {
            return Err(LmTrainError::InvalidInput(format!(
                "ASR audio file not found: `{}`",
                pair.audio_path.display()
            )));
        }

        let (prefix_ids, suffix_ids) = if let Some(ref tok) = tokenizer {
            let sys_prompt = pair.prompt.as_deref().unwrap_or("");
            let prefix_str = format!(
                "<|im_start|>system\n{sys_prompt}<|im_end|>\n<|im_start|>user\n<|audio_start|>"
            );
            let p_enc = tok.encode(prefix_str.as_str(), false).map_err(|e| {
                LmTrainError::Config(format!("failed to tokenize ASR ChatML prefix: {e}"))
            })?;
            (p_enc.get_ids().to_vec(), cached_suffix_ids.clone())
        } else {
            (Vec::new(), Vec::new())
        };

        let mut target_ids = if let Some(ref tok) = tokenizer {
            let response_text = format_asr_response_text(pair);
            let enc = tok.encode(response_text.as_str(), false).map_err(|e| {
                LmTrainError::Config(format!("failed to tokenize ASR target text: {e}"))
            })?;
            let mut ids: Vec<u32> = enc.get_ids().iter().map(|&id| id.min(max_id)).collect();
            if ids.last().copied() != Some(im_end) {
                ids.push(im_end);
            }
            ids
        } else if pair.text.trim().is_empty() && pair.skip_kd {
            vec![im_end]
        } else {
            encode_asr_target_tokens(&pair.text, None, spec.llm_vocab_size)
        };
        if target_ids.is_empty() {
            target_ids.push(im_end);
        }
        total_tokens += target_ids.len();
        samples.push(AutAsrSample {
            audio: AutAsrAudioSource::WavPath {
                path: pair.audio_path.clone(),
                num_mel_bins: spec.audio.num_mel_bins,
            },
            target_ids,
            prompt_prefix_ids: prefix_ids,
            prompt_suffix_ids: suffix_ids,
            skip_kd: pair.skip_kd,
        });
    }
    Ok((samples, total_tokens))
}

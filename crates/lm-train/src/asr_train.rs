//! Multimodal `AuT` (`Qwen3-ASR` style) Audio-Encoder + Projector + LLM Fine-Tuning Pipeline
//! (`clade:DES-545` §4.4).
//!
//! Wires [`AuTAudioTower`], [`MultimodalProjector`], [`MultimodalWrapper`], and a policy-controlled
//! LLM projection head into a complete, generic ASR fine-tuning engine supporting:
//! - Automatic architecture detection (`auto`, `cohere`, `aut-asr`) from `config.json` /
//!   `voice_config.json`
//! - Independent per-submodule policies (`freeze | lora | dora | qat | full`) and per-submodule LR
//!   scaling across `(encoder, projector, llm)`
//! - Warm-starting from an existing adapter (`init_adapter`) and KL-to-base regularization
//!   (`kl_coef`)
//! - Pure-Rust RIFF/WAVE PCM decoding + 16 kHz log-Mel spectrogram extraction via `tensa-autograd`
//! - Zero-GPU static planning (`--plan` / `--dry-run`) and standard Safetensors export/reload.
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    fmt,
    path::{Path, PathBuf},
    str::FromStr,
};

use half::{bf16, f16};
use safetensors::{Dtype as StDtype, SafeTensors, tensor::TensorView};
use serde::{Deserialize, Serialize};
use tensa_autograd::{MelSpecConfig, Variable, mel_spectrogram, no_grad};
use tensa_core::{
    DeviceKind,
    amp::{AutocastGuard, AutocastPolicy, bump_autocast_epoch},
};
use tensa_nn::Parameter;
use tensa_ops::TrainBackend;
use tensa_optim::{AdamW, Optimizer, ParamGroup, clip_grad_norm};
use tensa_tensor::{Device, PrimBackend, Tensor};
use tokenizers::Tokenizer;

use crate::{
    checkpoint::write_atomic_dir_with,
    error::{LmTrainError, Result},
    multimodal::{
        AuTAudioTower, AuTAudioTowerConfig, MultimodalProjector, MultimodalWrapper,
        MultimodalWrapperConfig, NamedOptimParam, PolicyLinear,
    },
    recipe_v2::SubmodulePolicy,
};

const MAX_ASR_JSONL_BYTES: u64 = 128 * 1024 * 1024;
const MAX_WAV_BYTES: u64 = 128 * 1024 * 1024;
const TARGET_SAMPLE_RATE: usize = 16_000;

fn map_ag(e: tensa_autograd::AutogradError) -> LmTrainError {
    LmTrainError::Config(e.to_string())
}

fn map_t(e: tensa_tensor::TensorError) -> LmTrainError {
    LmTrainError::Config(e.to_string())
}

fn map_opt(e: tensa_optim::OptimError) -> LmTrainError {
    LmTrainError::Config(e.to_string())
}

/// Supported ASR fine-tuning backend architecture selector (`--arch auto|cohere|aut-asr`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum AsrArchKind {
    /// Auto-detect from `config.json` / `voice_config.json` or model name hint.
    #[default]
    Auto,
    /// Cohere Transcribe 2.0 decoder-head LoRA track (`tensa-cohere-asr`).
    Cohere,
    /// Multimodal `AuT` Conv2d + Windowed `AudioTower` + Projector + LLM (`Qwen3-ASR` style).
    AutAsr,
}

impl fmt::Display for AsrArchKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Cohere => f.write_str("cohere"),
            Self::AutAsr => f.write_str("aut-asr"),
        }
    }
}

impl FromStr for AsrArchKind {
    type Err = LmTrainError;

    fn from_str(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "cohere" | "cohere_asr" | "cohere-asr" => Ok(Self::Cohere),
            "aut" | "aut-asr" | "aut_asr" | "qwen3-asr" | "qwen3_asr" => Ok(Self::AutAsr),
            other => Err(LmTrainError::Config(format!(
                "invalid ASR architecture `{other}` (expected `auto`, `cohere`, or `aut-asr`)"
            ))),
        }
    }
}

/// Parses a [`SubmodulePolicy`] from a CLI string (`freeze`, `lora`, `dora`, `qat`, `full`).
///
/// # Errors
/// Returns [`LmTrainError::Config`] on unrecognized policy strings.
pub fn parse_submodule_policy(raw: &str) -> Result<SubmodulePolicy> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "freeze" | "frozen" => Ok(SubmodulePolicy::Freeze),
        "lora" => Ok(SubmodulePolicy::Lora),
        "dora" => Ok(SubmodulePolicy::Dora),
        "qat" => Ok(SubmodulePolicy::Qat),
        "full" => Ok(SubmodulePolicy::Full),
        other => Err(LmTrainError::Config(format!(
            "invalid submodule policy `{other}` (expected `freeze`, `lora`, `dora`, `qat`, or \
             `full`)"
        ))),
    }
}

/// Resolves the concrete [`AsrArchKind`] (`Cohere` or `AutAsr`) for a model path or repo spec.
#[must_use]
#[allow(clippy::disallowed_methods)]
pub fn detect_asr_arch(model_spec: &str) -> AsrArchKind {
    let dir = Path::new(model_spec);
    if dir.is_dir() {
        let cfg_path = dir.join("config.json");
        if let Ok(raw) = std::fs::read_to_string(&cfg_path)
            && let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw)
        {
            if let Some(mt) = val.get("model_type").and_then(serde_json::Value::as_str) {
                let lower = mt.to_ascii_lowercase();
                if lower.contains("cohere") {
                    return AsrArchKind::Cohere;
                }
                if lower.contains("qwen3_asr")
                    || lower.contains("qwen3-asr")
                    || lower.contains("aut_asr")
                    || lower.contains("aut-asr")
                    || lower.contains("qwen2_audio")
                {
                    return AsrArchKind::AutAsr;
                }
            }
            if val.get("thinker_config").is_some()
                || val.get("audio_config").is_some()
                || val.get("audio_tower").is_some()
            {
                return AsrArchKind::AutAsr;
            }
        }
        let voice_cfg_path = dir.join("voice_config.json");
        if let Ok(raw) = std::fs::read_to_string(&voice_cfg_path)
            && let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw)
            && val.get("audio").is_some()
            && val.get("text").is_some()
        {
            return AsrArchKind::AutAsr;
        }
    }

    let lower = model_spec.trim().to_ascii_lowercase();
    if lower.contains("qwen3-asr")
        || lower.contains("qwen3_asr")
        || lower.contains("aut-asr")
        || lower.contains("aut_asr")
    {
        AsrArchKind::AutAsr
    } else {
        AsrArchKind::Cohere
    }
}

/// Complete `AuT` multimodal ASR architecture dimensions parsed from `config.json` or
/// `voice_config.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AutAsrModelSpec {
    /// Raw architecture tag (e.g. `qwen3_asr` or `aut_asr`).
    pub model_type: String,
    /// `AuT` audio encoder configuration.
    pub audio: AuTAudioTowerConfig,
    /// Target LLM hidden size matching the projector output.
    pub llm_hidden_size: usize,
    /// Target LLM vocabulary size.
    pub llm_vocab_size: usize,
}

impl AutAsrModelSpec {
    /// Canonical `0.6B` `AuT` ASR preset (`d_model=896, L_enc=18, H_llm=1024`).
    #[must_use]
    pub fn preset_0_6b() -> Self {
        Self {
            model_type: "qwen3_asr".to_owned(),
            audio: AuTAudioTowerConfig {
                num_mel_bins: 128,
                cnn_channels: 480,
                d_model: 896,
                num_heads: 14,
                ffn_dim: 3584,
                num_layers: 18,
                window_size: 104,
            },
            llm_hidden_size: 1024,
            llm_vocab_size: 151_936,
        }
    }

    /// Canonical `1.7B` `AuT` ASR preset (`d_model=1024, L_enc=24, H_llm=2048`).
    #[must_use]
    pub fn preset_1_7b() -> Self {
        Self {
            model_type: "qwen3_asr".to_owned(),
            audio: AuTAudioTowerConfig {
                num_mel_bins: 128,
                cnn_channels: 480,
                d_model: 1024,
                num_heads: 16,
                ffn_dim: 4096,
                num_layers: 24,
                window_size: 104,
            },
            llm_hidden_size: 2048,
            llm_vocab_size: 151_936,
        }
    }

    /// Resolves an [`AutAsrModelSpec`] from a local checkpoint directory (`config.json` or
    /// `voice_config.json`) or falls back to a known preset based on the model string.
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] if a local config file exists but contains invalid JSON or
    /// invalid dimensions.
    #[allow(clippy::disallowed_methods)]
    pub fn from_model_spec(model_spec: &str) -> Result<Self> {
        let dir = Path::new(model_spec);
        if dir.is_dir() {
            let cfg_path = dir.join("config.json");
            if cfg_path.is_file() {
                let raw = std::fs::read_to_string(&cfg_path)?;
                let root: serde_json::Value = serde_json::from_str(&raw)?;
                return Self::from_json_value(&root);
            }
            let voice_path = dir.join("voice_config.json");
            if voice_path.is_file() {
                let raw = std::fs::read_to_string(&voice_path)?;
                let root: serde_json::Value = serde_json::from_str(&raw)?;
                return Self::from_json_value(&root);
            }
        }
        let lower = model_spec.to_ascii_lowercase();
        if lower.contains("1.7b") || lower.contains("2b") {
            Ok(Self::preset_1_7b())
        } else {
            Ok(Self::preset_0_6b())
        }
    }

    /// Parses [`AutAsrModelSpec`] from a parsed `config.json` / `voice_config.json` object.
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] when parsed dimensions are invalid.
    pub fn from_json_value(root: &serde_json::Value) -> Result<Self> {
        let thinker = root.get("thinker_config").unwrap_or(root);
        let audio = thinker
            .get("audio_config")
            .or_else(|| root.get("audio_config"))
            .or_else(|| root.get("audio"))
            .unwrap_or(thinker);
        let text = thinker
            .get("text_config")
            .or_else(|| root.get("text_config"))
            .or_else(|| root.get("text"))
            .unwrap_or(thinker);

        let get_u = |obj: &serde_json::Value, keys: &[&str], def: usize| -> usize {
            for k in keys {
                if let Some(v) = obj
                    .get(*k)
                    .and_then(serde_json::Value::as_u64)
                    .and_then(|n| usize::try_from(n).ok())
                {
                    return v;
                }
            }
            def
        };

        let model_type = root
            .get("model_type")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("qwen3_asr")
            .to_owned();
        let num_mel_bins = get_u(audio, &["num_mel_bins", "numMelBins"], 128);
        let cnn_channels = get_u(
            audio,
            &["downsample_hidden_size", "cnn_channels", "cnnChannels"],
            480,
        );
        let d_model = get_u(audio, &["d_model", "dModel", "hidden_size"], 896);
        let num_heads = get_u(
            audio,
            &[
                "encoder_attention_heads",
                "num_heads",
                "numHeads",
                "num_attention_heads",
            ],
            14,
        );
        let ffn_dim = get_u(
            audio,
            &["encoder_ffn_dim", "ffn_dim", "ffnDim", "intermediate_size"],
            d_model.saturating_mul(4),
        );
        let num_layers = get_u(audio, &["encoder_layers", "num_layers", "numLayers"], 18);
        let n_window_infer = get_u(audio, &["n_window_infer"], 800);
        let window_size = get_u(
            audio,
            &["window_size", "windowSize"],
            aut_feat_out_len(n_window_infer).max(1),
        );
        let llm_hidden_size = get_u(
            text,
            &["hidden_size", "hiddenSize"],
            get_u(audio, &["output_dim", "outputDim"], 1024),
        );
        let llm_vocab_size = get_u(text, &["vocab_size", "vocabSize"], 151_936);

        if d_model == 0
            || num_heads == 0
            || !d_model.is_multiple_of(num_heads)
            || llm_vocab_size == 0
        {
            return Err(LmTrainError::Config(format!(
                "invalid AuT ASR spec: d_model={d_model}, num_heads={num_heads}, \
                 vocab={llm_vocab_size}"
            )));
        }

        Ok(Self {
            model_type,
            audio: AuTAudioTowerConfig {
                num_mel_bins,
                cnn_channels,
                d_model,
                num_heads,
                ffn_dim,
                num_layers,
                window_size,
            },
            llm_hidden_size,
            llm_vocab_size,
        })
    }
}

const fn aut_feat_out_len(input_len: usize) -> usize {
    let leave = input_len % 100;
    let extra = if leave == 0 {
        0
    } else {
        let f1 = (leave - 1) / 2 + 1;
        let f2 = (f1 - 1) / 2 + 1;
        (f2 - 1) / 2 + 1
    };
    extra + (input_len / 100) * 13
}

/// One audio-transcript pair loaded from an ASR training JSONL file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AsrPairExample {
    /// Resolved path to the audio waveform (`.wav`).
    pub audio_path: PathBuf,
    /// Target ground-truth transcript.
    pub text: String,
    /// Optional language tag.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    /// Optional conditioning prompt / domain hint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
}

#[derive(Debug, Deserialize)]
struct RawAsrPairRow {
    audio: String,
    text: String,
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    prompt: Option<String>,
}

/// Loads and validates `{"audio": "...", "text": "..."}` JSONL rows, resolving relative audio paths
/// against the JSONL file's parent directory.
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
        if row.audio.trim().is_empty() || row.text.trim().is_empty() {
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

/// Converts a 16 kHz mono waveform into a `[1, 1, num_mel_bins, T_mel]` log-Mel spectrogram tensor
/// suitable for [`AuTAudioTower::encode`].
///
/// # Errors
/// Propagates tensor or mel spectrogram extraction errors.
pub fn extract_asr_mel_tensor<B: PrimBackend + TrainBackend>(
    dev: &Device<B>,
    pcm_16k: &[f32],
    num_mel_bins: usize,
) -> Result<Tensor<B>> {
    let n_fft = 512_usize;
    let hop = 160_usize;
    let min_samples = n_fft + 8 * hop;
    let mut padded = pcm_16k.to_vec();
    if padded.len() < min_samples {
        padded.resize(min_samples, 0.0);
    }
    let wav_t = Tensor::from_slice_f32(dev, &padded, [1, padded.len()]).map_err(map_t)?;
    let cfg = MelSpecConfig {
        sample_rate: TARGET_SAMPLE_RATE,
        n_fft,
        hop_length: hop,
        n_mel: num_mel_bins,
        fmin: 0.0,
        fmax: 8_000.0,
        min_val: 1e-5,
    };
    let mel = no_grad(|| mel_spectrogram(&Variable::constant(wav_t), cfg)).map_err(map_ag)?;
    let dims = mel.dims();
    if dims.len() != 3 {
        return Err(LmTrainError::Config(format!(
            "unexpected mel_spectrogram rank: {dims:?}"
        )));
    }
    // `mel_spectrogram` outputs `[B, T_mel, n_mel]`; transpose to `[B, 1, n_mel, T_mel]`.
    mel.data()
        .permute(&[0, 2, 1])
        .map_err(map_t)?
        .contiguous()
        .map_err(map_t)?
        .reshape([dims[0], 1, dims[2], dims[1]])
        .map_err(map_t)
}

/// Pre-extracted training sample for [`AutAsrTrainer`].
#[derive(Debug, Clone)]
pub struct AutAsrSample<B: PrimBackend> {
    /// Mel spectrogram `[1, 1, num_mel_bins, T_mel]`.
    pub mel: Tensor<B>,
    /// Target token IDs `[L_tgt]` (clamped `< vocab_size`).
    pub target_ids: Vec<u32>,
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

/// Decodes WAV files for `pairs`, extracts log-Mel spectrograms, and tokenizes transcripts using
/// `model_dir/tokenizer.json` when present (falling back cleanly to byte tokens otherwise).
///
/// # Errors
/// Propagates WAV decoding or mel extraction errors.
#[allow(clippy::disallowed_methods)]
pub fn load_asr_samples_for_model_dir<B: PrimBackend + TrainBackend>(
    dev: &Device<B>,
    pairs: &[AsrPairExample],
    spec: &AutAsrModelSpec,
    model_dir: Option<&Path>,
) -> Result<(Vec<AutAsrSample<B>>, usize)> {
    let tokenizer = model_dir.and_then(|d| {
        let p = d.join("tokenizer.json");
        p.is_file().then(|| Tokenizer::from_file(&p).ok()).flatten()
    });
    let mut samples = Vec::with_capacity(pairs.len());
    let mut total_tokens = 0_usize;
    for pair in pairs {
        let pcm = read_wav_mono_16k(&pair.audio_path)?;
        let mel = extract_asr_mel_tensor(dev, &pcm, spec.audio.num_mel_bins)?;
        let target_ids =
            encode_asr_target_tokens(&pair.text, tokenizer.as_ref(), spec.llm_vocab_size);
        total_tokens += target_ids.len();
        samples.push(AutAsrSample { mel, target_ids });
    }
    Ok((samples, total_tokens))
}

/// Static zero-GPU training plan for `AuT` multimodal ASR fine-tuning (`--plan` / `--dry-run`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AutAsrTrainPlan {
    /// Architecture tag (`aut-asr`).
    pub arch: String,
    /// Model type string from `config.json`.
    pub model_type: String,
    /// Encoder submodule policy.
    pub encoder_policy: SubmodulePolicy,
    /// Projector submodule policy.
    pub projector_policy: SubmodulePolicy,
    /// LLM submodule policy.
    pub llm_policy: SubmodulePolicy,
    /// Total encoder parameters.
    pub encoder_total_params: usize,
    /// Trainable encoder parameters under `encoder_policy`.
    pub encoder_trainable_params: usize,
    /// Total projector parameters.
    pub projector_total_params: usize,
    /// Trainable projector parameters under `projector_policy`.
    pub projector_trainable_params: usize,
    /// Trainable LLM adapter/head parameters under `llm_policy`.
    pub llm_trainable_params: usize,
    /// Total trainable parameters across all submodules.
    pub total_trainable_params: usize,
    /// Number of training examples.
    pub num_examples: usize,
    /// Number of epochs.
    pub epochs: usize,
    /// Estimated total optimizer steps.
    pub total_steps: usize,
    /// Estimated peak memory in bytes.
    pub estimated_peak_bytes: usize,
}

impl AutAsrTrainPlan {
    /// Formats a concise human-readable plan table for CLI output.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn format_table(&self) -> String {
        let mib = |b: usize| b as f64 / (1024.0 * 1024.0);
        format!(
            "tensa train asr plan | arch={} | model_type={}\n  Policies         : encoder={:?}, \
             projector={:?}, llm={:?}\n  Encoder params   : {:.2} M trainable / {:.2} M total\n  \
             Projector params : {:.2} M trainable / {:.2} M total\n  LLM head params  : {:.2} M \
             trainable\n  Total trainable  : {:.2} M | examples={} | epochs={} | steps={}\n  Est. \
             peak memory : {:.1} MiB\n",
            self.arch,
            self.model_type,
            self.encoder_policy,
            self.projector_policy,
            self.llm_policy,
            self.encoder_trainable_params as f64 / 1e6,
            self.encoder_total_params as f64 / 1e6,
            self.projector_trainable_params as f64 / 1e6,
            self.projector_total_params as f64 / 1e6,
            self.llm_trainable_params as f64 / 1e6,
            self.total_trainable_params as f64 / 1e6,
            self.num_examples,
            self.epochs,
            self.total_steps,
            mib(self.estimated_peak_bytes),
        )
    }
}

fn linear_policy_trainable(in_d: usize, out_d: usize, pol: SubmodulePolicy, rank: usize) -> usize {
    let r = rank.max(1);
    match pol {
        SubmodulePolicy::Freeze => 0,
        SubmodulePolicy::Lora => r * in_d + out_d * r,
        SubmodulePolicy::Dora => r * in_d + out_d * r + out_d,
        SubmodulePolicy::Full | SubmodulePolicy::Qat => in_d.saturating_mul(out_d),
    }
}

/// Computes a zero-GPU static plan for [`AutAsrTrainer`].
#[must_use]
pub fn estimate_aut_asr_plan(
    spec: &AutAsrModelSpec,
    wrapper_cfg: &MultimodalWrapperConfig,
    num_examples: usize,
    epochs: usize,
    batch_size: usize,
) -> AutAsrTrainPlan {
    let a = &spec.audio;
    let f_out = a.num_mel_bins.div_ceil(2).div_ceil(2).div_ceil(2);
    let cnn_params = a.cnn_channels * 9
        + 2 * a.cnn_channels * a.cnn_channels * 9
        + a.cnn_channels * f_out * a.d_model;
    let layer_total = 4 * a.d_model * a.d_model + 2 * a.d_model * a.ffn_dim;
    let encoder_total_params = cnn_params + layer_total.saturating_mul(a.num_layers);

    let r = wrapper_cfg.adapter_rank.max(1);
    let ep = wrapper_cfg.encoder_policy;
    let enc_cnn_train = if matches!(ep, SubmodulePolicy::Full | SubmodulePolicy::Qat) {
        a.cnn_channels * 9 + 2 * a.cnn_channels * a.cnn_channels * 9
    } else {
        0
    };
    let enc_conv_out_train = linear_policy_trainable(a.cnn_channels * f_out, a.d_model, ep, r);
    let enc_layer_train = 4 * linear_policy_trainable(a.d_model, a.d_model, ep, r)
        + linear_policy_trainable(a.d_model, a.ffn_dim, ep, r)
        + linear_policy_trainable(a.ffn_dim, a.d_model, ep, r);
    let encoder_trainable_params =
        enc_cnn_train + enc_conv_out_train + enc_layer_train.saturating_mul(a.num_layers);

    let projector_total_params = a.d_model * a.d_model + a.d_model * spec.llm_hidden_size;
    let pp = wrapper_cfg.projector_policy;
    let projector_trainable_params = linear_policy_trainable(a.d_model, a.d_model, pp, r)
        + linear_policy_trainable(a.d_model, spec.llm_hidden_size, pp, r);

    let llm_trainable_params = linear_policy_trainable(
        spec.llm_hidden_size,
        spec.llm_vocab_size,
        wrapper_cfg.llm_policy,
        r,
    );
    let total_trainable_params =
        encoder_trainable_params + projector_trainable_params + llm_trainable_params;

    let steps_per_epoch = num_examples.max(1).div_ceil(batch_size.max(1));
    let total_steps = steps_per_epoch.saturating_mul(epochs.max(1));
    let base_bytes = (encoder_total_params
        + projector_total_params
        + spec.llm_hidden_size.saturating_mul(spec.llm_vocab_size))
    .saturating_mul(2);
    let train_bytes = total_trainable_params.saturating_mul(16);
    let estimated_peak_bytes = base_bytes
        .saturating_add(train_bytes)
        .saturating_add(64 * 1024 * 1024);

    AutAsrTrainPlan {
        arch: "aut-asr".to_owned(),
        model_type: spec.model_type.clone(),
        encoder_policy: wrapper_cfg.encoder_policy,
        projector_policy: wrapper_cfg.projector_policy,
        llm_policy: wrapper_cfg.llm_policy,
        encoder_total_params,
        encoder_trainable_params,
        projector_total_params,
        projector_trainable_params,
        llm_trainable_params,
        total_trainable_params,
        num_examples,
        epochs,
        total_steps,
        estimated_peak_bytes,
    }
}

/// Training hyperparameters for [`AutAsrTrainer`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AutAsrTrainConfig {
    /// Multimodal submodule policy & LR-scale configuration.
    pub wrapper: MultimodalWrapperConfig,
    /// Peak AdamW learning rate.
    pub lr: f32,
    /// Decoupled weight decay.
    pub weight_decay: f32,
    /// KL-to-base anchor coefficient (`0.0` disables; `0.1` prevents catastrophic forgetting).
    pub kl_coef: f32,
    /// Training epochs.
    pub epochs: usize,
    /// Global gradient clip norm (`<= 0.0` disables).
    pub max_grad_norm: f32,
    /// Optional warm-start adapter directory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub init_adapter: Option<PathBuf>,
}

impl Default for AutAsrTrainConfig {
    fn default() -> Self {
        Self {
            wrapper: MultimodalWrapperConfig::default(),
            lr: 1e-3,
            weight_decay: 0.01,
            kl_coef: 0.1,
            epochs: 5,
            max_grad_norm: 1.0,
            init_adapter: None,
        }
    }
}

/// Per-epoch metrics reported by [`AutAsrTrainer::fit`].
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AutAsrEpochMetrics {
    /// 1-based epoch index.
    pub epoch: usize,
    /// Total epochs.
    pub total_epochs: usize,
    /// Mean total loss (`ce_loss + kl_coef * kl_loss`).
    pub total_loss: f32,
    /// Mean cross-entropy loss.
    pub ce_loss: f32,
    /// Mean KL-to-base divergence loss.
    pub kl_loss: f32,
    /// Token argmax accuracy (`0.0..=1.0`).
    pub token_accuracy: f32,
    /// Learning rate used in this epoch.
    pub lr: f32,
}

/// Export metadata returned by [`AutAsrTrainer::export_safetensors`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AutAsrExportReport {
    /// Exported weight file (`adapter_model.safetensors` or `model.safetensors`).
    pub weights_file: String,
    /// Number of tensors serialized.
    pub tensor_count: usize,
    /// Total serialized parameter count.
    pub total_params: usize,
    /// BLAKE3 digest of the serialized Safetensors file.
    pub blake3_hex: String,
}

/// End-to-end differentiable `AuT` Multimodal ASR Trainer (`AudioTower + Projector + LLM Head`).
#[derive(Debug)]
pub struct AutAsrTrainer<B: PrimBackend + TrainBackend> {
    spec: AutAsrModelSpec,
    wrapper: MultimodalWrapper<B, AuTAudioTower<B>>,
    llm_head: PolicyLinear<B>,
    config: AutAsrTrainConfig,
}

impl<B: PrimBackend + TrainBackend> AutAsrTrainer<B> {
    /// Initializes an [`AutAsrTrainer`] on `dev` with independent `(encoder, projector, llm)`
    /// submodule policies.
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] if hyperparameters or dimensions are invalid.
    pub fn new(dev: &Device<B>, spec: AutAsrModelSpec, config: AutAsrTrainConfig) -> Result<Self> {
        if !config.lr.is_finite() || config.lr <= 0.0 {
            return Err(LmTrainError::Config(format!(
                "ASR lr must be positive finite, got {}",
                config.lr
            )));
        }
        if !config.kl_coef.is_finite() || config.kl_coef < 0.0 {
            return Err(LmTrainError::Config(format!(
                "ASR kl_coef must be finite >= 0, got {}",
                config.kl_coef
            )));
        }
        let tower = AuTAudioTower::new(dev, spec.audio.clone(), &config.wrapper)?;
        let projector = MultimodalProjector::new(
            dev,
            spec.audio.d_model,
            spec.llm_hidden_size,
            &config.wrapper,
        )?;
        let wrapper = MultimodalWrapper::new(tower, projector, config.wrapper.clone());
        let llm_head = PolicyLinear::new(
            dev,
            "llm.lm_head",
            spec.llm_hidden_size,
            spec.llm_vocab_size,
            false,
            config.wrapper.llm_policy,
            config.wrapper.adapter_rank,
            config.wrapper.adapter_alpha,
            config.wrapper.qat_bits,
            config.wrapper.qat_group_size,
        )?;
        let trainer = Self {
            spec,
            wrapper,
            llm_head,
            config,
        };
        if let Some(ref init_dir) = trainer.config.init_adapter {
            trainer.load_safetensors_dir(init_dir, true)?;
        }
        Ok(trainer)
    }

    /// Returns the underlying [`AutAsrModelSpec`].
    #[must_use]
    pub const fn spec(&self) -> &AutAsrModelSpec {
        &self.spec
    }

    /// Collects all trainable [`NamedOptimParam`] entries across encoder, projector, and LLM head.
    #[must_use]
    pub fn optim_params(&self) -> Vec<NamedOptimParam<B>> {
        let mut out = self.wrapper.optim_params();
        self.llm_head
            .collect_optim_params(self.config.wrapper.llm_lr_scale, &mut out);
        out
    }

    /// Collects all named [`Parameter`] handles (trainable and frozen) for checkpoint I/O.
    #[must_use]
    pub fn all_parameters(&self) -> BTreeMap<String, Parameter<B>> {
        let mut out = self.wrapper.all_parameters();
        self.llm_head.collect_all_parameters(&mut out);
        out
    }

    /// Loads matching base or adapter tensors from `dir` (`adapter_model.safetensors`,
    /// `model.safetensors`, or sharded `*.safetensors`), returning the number of matched tensors.
    ///
    /// # Errors
    /// Returns [`LmTrainError::Weight`] on shape mismatch or when `strict` is true and no tensors
    /// matched.
    #[allow(clippy::disallowed_methods)]
    pub fn load_safetensors_dir(&self, dir: &Path, strict: bool) -> Result<usize> {
        let mut files = Vec::new();
        for name in ["adapter_model.safetensors", "model.safetensors"] {
            let candidate = dir.join(name);
            if candidate.is_file() {
                files.push(candidate);
                break;
            }
        }
        if files.is_empty() && dir.is_dir() {
            for entry in std::fs::read_dir(dir)?.flatten() {
                let p = entry.path();
                if p.is_file()
                    && p.extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
                {
                    files.push(p);
                }
            }
            files.sort();
        }
        if files.is_empty() {
            if strict {
                return Err(LmTrainError::Weight {
                    name: dir.display().to_string(),
                    reason: "no .safetensors file found in directory".to_owned(),
                });
            }
            return Ok(0);
        }

        let params = self.all_parameters();
        let mut loaded = 0_usize;
        for file_path in files {
            let raw = std::fs::read(&file_path)?;
            let st = SafeTensors::deserialize(&raw).map_err(|e| LmTrainError::Weight {
                name: file_path.display().to_string(),
                reason: e.to_string(),
            })?;
            for (name, param) in &params {
                let candidate_keys = [
                    name.as_str(),
                    name.strip_prefix("audio_tower.").unwrap_or(name.as_str()),
                ];
                let thinker_key = format!("thinker.{name}");
                let tv_opt = candidate_keys
                    .iter()
                    .find_map(|k| st.tensor(k).ok())
                    .or_else(|| st.tensor(&thinker_key).ok());
                let Some(tv) = tv_opt else {
                    continue;
                };
                let expected_shape = param.data().dims().to_vec();
                if tv.shape() != expected_shape.as_slice() {
                    return Err(LmTrainError::Weight {
                        name: name.clone(),
                        reason: format!(
                            "shape mismatch: file {:?} vs model {expected_shape:?}",
                            tv.shape()
                        ),
                    });
                }
                let f32_vals = decode_safetensor_to_f32(name, &tv)?;
                let dev = param.data().device().clone();
                let new_t =
                    Tensor::from_slice_f32(&dev, &f32_vals, expected_shape).map_err(map_t)?;
                param.set_data(new_t);
                loaded += 1;
            }
        }
        if strict && loaded == 0 {
            return Err(LmTrainError::Weight {
                name: dir.display().to_string(),
                reason: "strict load matched 0 tensors in adapter/checkpoint".to_owned(),
            });
        }
        Ok(loaded)
    }

    /// Runs `mel -> AudioTower -> Projector -> LLM Head`, returning `[T_out, V]` logits.
    ///
    /// # Errors
    /// Propagates autograd or shape errors.
    pub fn forward_logits(&self, mel: &Tensor<B>) -> Result<Variable<B>> {
        let proj = self
            .wrapper
            .encode_and_project(&Variable::constant(mel.clone()))?;
        let logits_3d = self.llm_head.forward(&proj)?; // [1, T_out, V]
        let dims = logits_3d.dims();
        logits_3d.reshape([dims[1], dims[2]]).map_err(map_ag)
    }

    /// Trains over `samples` using multi-group `AdamW` (respecting per-submodule `lr_scale` and
    /// `apply_weight_decay`) and optional KL-to-base anchor regularization (`kl_coef`).
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] if `samples` is empty or no parameters are trainable.
    #[allow(clippy::cast_precision_loss)]
    pub fn fit<F>(
        &self,
        samples: &[AutAsrSample<B>],
        mut on_epoch: F,
    ) -> Result<Vec<AutAsrEpochMetrics>>
    where
        F: FnMut(&AutAsrEpochMetrics),
    {
        if samples.is_empty() {
            return Err(LmTrainError::InvalidInput(
                "AutAsrTrainer::fit requires at least 1 sample".to_owned(),
            ));
        }
        let optim_entries = self.optim_params();
        if optim_entries.is_empty() {
            return Err(LmTrainError::Config(
                "all ASR submodules are frozen (0 trainable parameters)".to_owned(),
            ));
        }

        // Snapshot frozen step-0 reference logits when KL anchor is enabled.
        let ref_probs: Vec<Option<Tensor<B>>> = if self.config.kl_coef > 0.0 {
            let mut refs = Vec::with_capacity(samples.len());
            for s in samples {
                let p = no_grad(|| -> Result<Tensor<B>> {
                    let logits = self.forward_logits(&s.mel)?;
                    let t_out = logits.dims()[0];
                    let aligned_len = t_out.min(s.target_ids.len()).max(1);
                    let sliced = logits.narrow(0, 0, aligned_len).map_err(map_ag)?;
                    let probs = sliced.softmax(-1).map_err(map_ag)?;
                    Ok(probs.data().clone())
                })?;
                refs.push(Some(p));
            }
            refs
        } else {
            vec![None; samples.len()]
        };

        // Group parameters by `(lr_scale_bits, apply_weight_decay)` for `AdamW`.
        type BucketEntry<B> = (f32, bool, Vec<Parameter<B>>);
        let mut group_buckets: BTreeMap<(u32, bool), BucketEntry<B>> = BTreeMap::new();
        for entry in &optim_entries {
            let key = (entry.lr_scale.to_bits(), entry.apply_weight_decay);
            let bucket = group_buckets
                .entry(key)
                .or_insert_with(|| (entry.lr_scale, entry.apply_weight_decay, Vec::new()));
            bucket.2.push(entry.param.clone());
        }
        let param_groups: Vec<ParamGroup<B>> = group_buckets
            .into_values()
            .map(|(lr_scale, wd, params)| {
                let wd_val = if wd { self.config.weight_decay } else { 0.0 };
                ParamGroup::new(params, self.config.lr, wd_val).with_lr_scale(lr_scale)
            })
            .collect();
        let all_trainable_params: Vec<Parameter<B>> =
            optim_entries.iter().map(|e| e.param.clone()).collect();

        let mut opt = AdamW::new(param_groups);
        let epochs = self.config.epochs.max(1);
        let mut history = Vec::with_capacity(epochs);
        let use_bf16 = samples
            .first()
            .is_some_and(|s| s.mel.device().backend().caps().kind != DeviceKind::Cpu);

        for ep in 0..epochs {
            let lr_now = cosine_epoch_lr(ep, epochs, self.config.lr);
            opt.set_lr(lr_now);
            let mut ep_total = 0.0_f64;
            let mut ep_ce = 0.0_f64;
            let mut ep_kl = 0.0_f64;
            let mut ep_correct = 0_usize;
            let mut ep_tokens = 0_usize;

            struct DetachedAsrStepMetrics<B: PrimBackend> {
                total: Tensor<B>,
                ce: Tensor<B>,
                kl: Option<Tensor<B>>,
                pred_ids: Tensor<B>,
                tgt_i32: Vec<i32>,
            }
            // Defer host readbacks until epoch end and compute token argmax on device so zero
            // mid-step D2H syncs or full `[T_out, V]` logit downloads stall GPU execution.
            let mut detached_metrics: Vec<DetachedAsrStepMetrics<B>> =
                Vec::with_capacity(samples.len());

            for (sample, ref_p_opt) in samples.iter().zip(&ref_probs) {
                opt.zero_grad();
                let (aligned_logits, ce, kl_opt, loss, tgt_i32) = {
                    let _amp_guard = use_bf16.then(|| AutocastGuard::enter(AutocastPolicy::Bf16));
                    let logits = self.forward_logits(&sample.mel)?;
                    let logits_f32 = if logits.dtype() != tensa_core::DType::F32 {
                        logits.to_dtype(tensa_core::DType::F32).map_err(map_ag)?
                    } else {
                        logits
                    };
                    let t_out = logits_f32.dims()[0];
                    let vocab = logits_f32.dims()[1];
                    let aligned_len = t_out.min(sample.target_ids.len()).max(1);
                    let aligned_logits = logits_f32.narrow(0, 0, aligned_len).map_err(map_ag)?;
                    let tgt_i32: Vec<i32> = (0..aligned_len)
                        .map(|i| {
                            let id = sample
                                .target_ids
                                .get(i)
                                .copied()
                                .unwrap_or(0)
                                .min((vocab - 1) as u32);
                            id as i32
                        })
                        .collect();
                    let dev = sample.mel.device().clone();
                    let tgt_t =
                        Tensor::from_slice_i32(&dev, &tgt_i32, [aligned_len]).map_err(map_t)?;
                    let ce = aligned_logits
                        .cross_entropy_logits(&tgt_t)
                        .map_err(map_ag)?;

                    let (loss, kl_opt) = if let Some(ref_p) = ref_p_opt
                        && self.config.kl_coef > 0.0
                    {
                        let log_p = aligned_logits.log_softmax(-1).map_err(map_ag)?;
                        let ref_v = Variable::constant(ref_p.clone());
                        let ref_log = ref_v
                            .clamp(1e-7, 1.0)
                            .map_err(map_ag)?
                            .log()
                            .map_err(map_ag)?;
                        let kl = ref_v
                            .mul(&ref_log.sub(&log_p).map_err(map_ag)?)
                            .map_err(map_ag)?
                            .sum_dim(-1, false)
                            .map_err(map_ag)?
                            .mean_all()
                            .map_err(map_ag)?;
                        let total = ce
                            .add(&kl.mul_scalar(self.config.kl_coef).map_err(map_ag)?)
                            .map_err(map_ag)?;
                        (total, Some(kl.data().clone()))
                    } else {
                        (ce.clone(), None)
                    };

                    loss.backward().map_err(map_ag)?;
                    (aligned_logits, ce, kl_opt, loss, tgt_i32)
                };

                if self.config.max_grad_norm > 0.0 {
                    let _ = clip_grad_norm(&all_trainable_params, self.config.max_grad_norm)
                        .map_err(map_opt)?;
                }
                opt.step().map_err(map_opt)?;
                bump_autocast_epoch();

                // Compute predicted token IDs on device (`[aligned_len]` I32 instead of copying
                // `[aligned_len, vocab_size]` F32 to host!).
                let pred_ids = aligned_logits.data().argmax(-1, false).map_err(map_t)?;
                detached_metrics.push(DetachedAsrStepMetrics {
                    total: loss.data().clone(),
                    ce: ce.data().clone(),
                    kl: kl_opt,
                    pred_ids,
                    tgt_i32,
                });
            }

            for m in detached_metrics {
                let total_val = m.total.to_vec_f32().map_err(map_t)?[0];
                let ce_val = m.ce.to_vec_f32().map_err(map_t)?[0];
                let kl_val = match m.kl {
                    Some(kt) => kt.to_vec_f32().map_err(map_t)?[0].max(0.0),
                    None => 0.0_f32,
                };
                let preds = m.pred_ids.to_vec_i32().map_err(map_t)?;
                for (&pred, &tgt) in preds.iter().zip(&m.tgt_i32) {
                    if pred == tgt {
                        ep_correct += 1;
                    }
                    ep_tokens += 1;
                }
                ep_total += f64::from(total_val);
                ep_ce += f64::from(ce_val);
                ep_kl += f64::from(kl_val);
            }

            let denom = samples.len() as f64;
            let metrics = AutAsrEpochMetrics {
                epoch: ep + 1,
                total_epochs: epochs,
                total_loss: (ep_total / denom) as f32,
                ce_loss: (ep_ce / denom) as f32,
                kl_loss: (ep_kl / denom) as f32,
                token_accuracy: (ep_correct as f32) / (ep_tokens.max(1) as f32),
                lr: lr_now,
            };
            on_epoch(&metrics);
            history.push(metrics);
        }

        Ok(history)
    }

    /// Exports trained weights to `out_dir` as standard Safetensors (`adapter_model.safetensors`
    /// when any submodule uses LoRA/DoRA/Freeze, or `model.safetensors` for all-Full/QAT) along
    /// with `adapter_config.json`.
    ///
    /// # Errors
    /// Propagates filesystem or serialization errors.
    #[allow(clippy::disallowed_methods)]
    pub fn export_safetensors(&self, out_dir: &Path) -> Result<AutAsrExportReport> {
        let is_full_model = matches!(
            (
                self.config.wrapper.encoder_policy,
                self.config.wrapper.projector_policy,
                self.config.wrapper.llm_policy,
            ),
            (
                SubmodulePolicy::Full | SubmodulePolicy::Qat,
                SubmodulePolicy::Full | SubmodulePolicy::Qat,
                SubmodulePolicy::Full | SubmodulePolicy::Qat,
            )
        );
        let weights_file = if is_full_model {
            "model.safetensors".to_owned()
        } else {
            "adapter_model.safetensors".to_owned()
        };

        let mut export_map: BTreeMap<String, Parameter<B>> = BTreeMap::new();
        if is_full_model {
            export_map = self.all_parameters();
        } else {
            for entry in self.optim_params() {
                export_map.insert(entry.name, entry.param);
            }
        }

        let mut raw_bufs: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::with_capacity(export_map.len());
        let mut total_params = 0_usize;
        for (name, param) in &export_map {
            let t = param.data();
            let shape = t.dims().to_vec();
            let vals = t.to_vec_f32().map_err(map_t)?;
            total_params += vals.len();
            let mut bytes = Vec::with_capacity(vals.len() * 4);
            for v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            raw_bufs.push((name.clone(), shape, bytes));
        }

        let mut views = Vec::with_capacity(raw_bufs.len());
        for (name, shape, bytes) in &raw_bufs {
            let tv = TensorView::new(StDtype::F32, shape.clone(), bytes).map_err(|e| {
                LmTrainError::Weight {
                    name: name.clone(),
                    reason: e.to_string(),
                }
            })?;
            views.push((name.as_str(), tv));
        }
        let st_bytes = safetensors::serialize(views, None).map_err(|e| LmTrainError::Weight {
            name: weights_file.clone(),
            reason: e.to_string(),
        })?;
        let blake3_hex = blake3::hash(&st_bytes).to_hex().to_string();
        let tensor_count = raw_bufs.len();

        let meta_json = serde_json::json!({
            "arch": "aut-asr",
            "model_type": self.spec.model_type,
            "weights_file": weights_file,
            "rank": self.config.wrapper.adapter_rank,
            "alpha": self.config.wrapper.adapter_alpha,
            "encoder_policy": self.config.wrapper.encoder_policy,
            "projector_policy": self.config.wrapper.projector_policy,
            "llm_policy": self.config.wrapper.llm_policy,
            "spec": self.spec,
            "tensor_count": tensor_count,
            "total_params": total_params,
            "blake3": blake3_hex,
        });
        let meta_bytes = serde_json::to_vec_pretty(&meta_json)?;
        let weights_file_clone = weights_file.clone();

        write_atomic_dir_with(out_dir, |staging| {
            std::fs::write(staging.join(&weights_file_clone), &st_bytes)?;
            std::fs::write(staging.join("adapter_config.json"), &meta_bytes)?;
            Ok(())
        })?;

        Ok(AutAsrExportReport {
            weights_file,
            tensor_count,
            total_params,
            blake3_hex,
        })
    }
}

pub(crate) fn decode_safetensor_to_f32(name: &str, tv: &TensorView<'_>) -> Result<Vec<f32>> {
    match tv.dtype() {
        StDtype::F32 => Ok(tv
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect()),
        StDtype::BF16 => Ok(tv
            .data()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16::from_le_bytes(b).to_f32())
            .collect()),
        StDtype::F16 => Ok(tv
            .data()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| f16::from_le_bytes(b).to_f32())
            .collect()),
        other => Err(LmTrainError::Weight {
            name: name.to_owned(),
            reason: format!("unsupported safetensors dtype {other:?} (expected F32/BF16/F16)"),
        }),
    }
}

#[allow(clippy::cast_precision_loss)]
fn cosine_epoch_lr(epoch: usize, total_epochs: usize, peak_lr: f32) -> f32 {
    if total_epochs <= 1 {
        return peak_lr;
    }
    let progress = (epoch as f32) / ((total_epochs - 1) as f32);
    let min_lr = peak_lr * 0.1;
    min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + (std::f32::consts::PI * progress).cos())
}

#[cfg(test)]
#[allow(clippy::disallowed_methods, clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::sync::Arc;

    use tensa_cpu::CpuContext;

    use super::*;

    fn write_test_wav_pcm16(path: &Path, sample_rate: u32, samples: &[i16]) {
        let data_bytes = (samples.len() * 2) as u32;
        let riff_size = 36 + data_bytes;
        let mut buf = Vec::with_capacity((44 + data_bytes) as usize);
        buf.extend_from_slice(b"RIFF");
        buf.extend_from_slice(&riff_size.to_le_bytes());
        buf.extend_from_slice(b"WAVE");
        buf.extend_from_slice(b"fmt ");
        buf.extend_from_slice(&16_u32.to_le_bytes());
        buf.extend_from_slice(&1_u16.to_le_bytes()); // PCM
        buf.extend_from_slice(&1_u16.to_le_bytes()); // mono
        buf.extend_from_slice(&sample_rate.to_le_bytes());
        buf.extend_from_slice(&(sample_rate * 2).to_le_bytes());
        buf.extend_from_slice(&2_u16.to_le_bytes());
        buf.extend_from_slice(&16_u16.to_le_bytes());
        buf.extend_from_slice(b"data");
        buf.extend_from_slice(&data_bytes.to_le_bytes());
        for &s in samples {
            buf.extend_from_slice(&s.to_le_bytes());
        }
        std::fs::write(path, buf).expect("write wav");
    }

    #[test]
    fn test_should_detect_asr_arch_from_config_json_and_presets() {
        let tmp = tempfile::tempdir().expect("tmp");
        let qwen_dir = tmp.path().join("qwen_asr");
        std::fs::create_dir_all(&qwen_dir).expect("mkdir");
        std::fs::write(
            qwen_dir.join("config.json"),
            r#"{"model_type":"qwen3_asr","thinker_config":{"audio_config":{"num_mel_bins":128,"d_model":896,"encoder_attention_heads":14,"encoder_layers":18},"text_config":{"hidden_size":1024,"vocab_size":151936}}}"#,
        )
        .expect("write");
        assert_eq!(
            detect_asr_arch(&qwen_dir.to_string_lossy()),
            AsrArchKind::AutAsr
        );
        let spec = AutAsrModelSpec::from_model_spec(&qwen_dir.to_string_lossy()).expect("spec");
        assert_eq!(spec.audio.d_model, 896);
        assert_eq!(spec.llm_hidden_size, 1024);

        let cohere_dir = tmp.path().join("cohere_asr");
        std::fs::create_dir_all(&cohere_dir).expect("mkdir");
        std::fs::write(
            cohere_dir.join("config.json"),
            r#"{"model_type":"cohere_asr"}"#,
        )
        .expect("write");
        assert_eq!(
            detect_asr_arch(&cohere_dir.to_string_lossy()),
            AsrArchKind::Cohere
        );
        assert_eq!(detect_asr_arch("Qwen/Qwen3-ASR-0.6B"), AsrArchKind::AutAsr);
        assert_eq!(detect_asr_arch("nano"), AsrArchKind::Cohere);
    }

    #[test]
    fn test_should_read_wav_and_extract_log_mel_features() {
        let tmp = tempfile::tempdir().expect("tmp");
        let wav_path = tmp.path().join("tone.wav");
        let pcm: Vec<i16> = (0..3200)
            .map(|i| ((i as f32 * 0.1).sin() * 12_000.0) as i16)
            .collect();
        write_test_wav_pcm16(&wav_path, 16_000, &pcm);

        let mono = read_wav_mono_16k(&wav_path).expect("read wav");
        assert_eq!(mono.len(), 3200);
        let dev = Device::new(Arc::new(CpuContext::new())).expect("cpu");
        let mel = extract_asr_mel_tensor(&dev, &mono, 16).expect("mel");
        assert_eq!(mel.dims()[0], 1);
        assert_eq!(mel.dims()[1], 1);
        assert_eq!(mel.dims()[2], 16);
        assert!(mel.dims()[3] >= 8);
        assert!(
            mel.to_vec_f32()
                .expect("host")
                .iter()
                .all(|v| v.is_finite())
        );
    }

    #[test]
    fn test_should_train_aut_asr_forward_backward_export_and_reload_on_cpu() {
        let dev = Device::new(Arc::new(CpuContext::new())).expect("cpu");
        let spec = AutAsrModelSpec {
            model_type: "qwen3_asr".to_owned(),
            audio: AuTAudioTowerConfig {
                num_mel_bins: 16,
                cnn_channels: 8,
                d_model: 16,
                num_heads: 4,
                ffn_dim: 32,
                num_layers: 1,
                window_size: 4,
            },
            llm_hidden_size: 16,
            llm_vocab_size: 12,
        };
        let wrapper_cfg = MultimodalWrapperConfig {
            encoder_policy: SubmodulePolicy::Lora,
            projector_policy: SubmodulePolicy::Full,
            llm_policy: SubmodulePolicy::Lora,
            encoder_lr_scale: 1.0,
            projector_lr_scale: 2.0,
            llm_lr_scale: 1.0,
            adapter_rank: 4,
            adapter_alpha: 8.0,
            qat_bits: 4,
            qat_group_size: 32,
        };
        let plan = estimate_aut_asr_plan(&spec, &wrapper_cfg, 2, 6, 1);
        assert!(plan.total_trainable_params > 0);
        assert!(plan.format_table().contains("aut-asr"));

        let cfg = AutAsrTrainConfig {
            wrapper: wrapper_cfg.clone(),
            lr: 2e-2,
            weight_decay: 0.0,
            kl_coef: 0.05,
            epochs: 8,
            max_grad_norm: 1.0,
            init_adapter: None,
        };
        let trainer = AutAsrTrainer::new(&dev, spec.clone(), cfg).expect("trainer");
        let mel1 = Tensor::randn(&dev, [1, 1, 16, 24]).expect("mel1");
        let mel2 = Tensor::randn(&dev, [1, 1, 16, 24]).expect("mel2");
        let samples = vec![
            AutAsrSample {
                mel: mel1.clone(),
                target_ids: vec![2, 5, 7],
            },
            AutAsrSample {
                mel: mel2,
                target_ids: vec![1, 3, 9],
            },
        ];

        let history = trainer.fit(&samples, |_| {}).expect("fit");
        assert_eq!(history.len(), 8);
        assert!(
            history.last().expect("last").ce_loss < history.first().expect("first").ce_loss,
            "ASR CE loss must decrease: first={:?} last={:?}",
            history.first(),
            history.last()
        );

        // Export adapter safetensors and verify reload into a fresh trainer matches weights.
        let tmp = tempfile::tempdir().expect("tmp");
        let exp = trainer.export_safetensors(tmp.path()).expect("export");
        assert_eq!(exp.weights_file, "adapter_model.safetensors");
        assert!(exp.tensor_count > 0);
        assert!(tmp.path().join("adapter_config.json").is_file());

        let reloaded = AutAsrTrainer::new(
            &dev,
            spec,
            AutAsrTrainConfig {
                wrapper: wrapper_cfg,
                init_adapter: Some(tmp.path().to_path_buf()),
                ..AutAsrTrainConfig::default()
            },
        )
        .expect("reload");
        let orig_params = trainer.optim_params();
        let new_params = reloaded.optim_params();
        assert_eq!(orig_params.len(), new_params.len());
        for (a, b) in orig_params.iter().zip(&new_params) {
            let va = a.param.data().to_vec_f32().expect("va");
            let vb = b.param.data().to_vec_f32().expect("vb");
            assert_eq!(va.len(), vb.len());
            for (x, y) in va.iter().zip(&vb) {
                assert!(
                    (x - y).abs() < 1e-6,
                    "param `{}` mismatch: {x} vs {y}",
                    a.name
                );
            }
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn test_should_train_aut_asr_bf16_gpu_argmax_on_metal() {
        let Ok(metal) = tensa_metal::MetalContext::new() else {
            return;
        };
        let dev = Device::new(Arc::new(metal)).expect("metal device");
        let spec = AutAsrModelSpec {
            model_type: "qwen3_asr".to_owned(),
            audio: AuTAudioTowerConfig {
                num_mel_bins: 16,
                cnn_channels: 8,
                d_model: 16,
                num_heads: 4,
                ffn_dim: 32,
                num_layers: 1,
                window_size: 4,
            },
            llm_hidden_size: 16,
            llm_vocab_size: 12,
        };
        let wrapper_cfg = MultimodalWrapperConfig {
            encoder_policy: SubmodulePolicy::Lora,
            projector_policy: SubmodulePolicy::Full,
            llm_policy: SubmodulePolicy::Lora,
            encoder_lr_scale: 1.0,
            projector_lr_scale: 2.0,
            llm_lr_scale: 1.0,
            adapter_rank: 4,
            adapter_alpha: 8.0,
            qat_bits: 4,
            qat_group_size: 32,
        };
        let cfg = AutAsrTrainConfig {
            wrapper: wrapper_cfg,
            lr: 2e-2,
            weight_decay: 0.0,
            kl_coef: 0.05,
            epochs: 6,
            max_grad_norm: 1.0,
            init_adapter: None,
        };
        let trainer = AutAsrTrainer::new(&dev, spec, cfg).expect("trainer");
        let mel1 = Tensor::randn(&dev, [1, 1, 16, 24]).expect("mel1");
        let mel2 = Tensor::randn(&dev, [1, 1, 16, 24]).expect("mel2");
        let samples = vec![
            AutAsrSample {
                mel: mel1,
                target_ids: vec![2, 5, 7],
            },
            AutAsrSample {
                mel: mel2,
                target_ids: vec![1, 3, 9],
            },
        ];
        let history = trainer.fit(&samples, |_| {}).expect("fit on metal");
        assert_eq!(history.len(), 6);
        let first = history.first().expect("first");
        let last = history.last().expect("last");
        assert!(first.ce_loss.is_finite() && last.ce_loss.is_finite());
        assert!(
            last.ce_loss < first.ce_loss,
            "Metal BF16 ASR CE loss must decrease: first={first:?} last={last:?}"
        );
    }
}

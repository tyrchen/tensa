use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use tensa_autograd::{MelSpecConfig, Variable, mel_spectrogram, no_grad};
use tensa_ops::TrainBackend;
use tensa_tensor::{Device, PrimBackend, Tensor};
use tokenizers::Tokenizer;

use super::{map_ag, map_t, spec::AutAsrModelSpec};
use crate::error::{LmTrainError, Result};

const MAX_ASR_JSONL_BYTES: u64 = 128 * 1024 * 1024;
const MAX_WAV_BYTES: u64 = 128 * 1024 * 1024;
const TARGET_SAMPLE_RATE: usize = 16_000;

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
/// suitable for [`crate::multimodal::AuTAudioTower::encode`].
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

/// Pre-extracted training sample for [`super::AutAsrTrainer`].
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

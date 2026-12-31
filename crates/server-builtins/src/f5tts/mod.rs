//! On-demand F5-TTS v1 Base + Vocos24k GPU loader, hot-swappable LoRA synthesis actor,
//! and F5-TTS voice/LoRA library routes backed by [`tensa_runtime::ModelManager`].
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods)]

mod actor;
mod discovery;
#[cfg(test)]
mod tests;
mod voices;

use std::sync::Arc;

use tensa_f5_tts::{
    DEFAULT_F5_CHUNK_MAX_UNITS, F5VoiceName, F5VoiceStore, MAX_REF_TEXT_BYTES, chunk_f5_text,
    decode_wav_bytes_24k_normalized, encode_wav_pcm16_24k_bytes, normalize_ref_text,
};
use tokio::sync::mpsc;

pub use self::{
    actor::{F5StreamEvent, F5SynthStats, F5TtsActorHandle, F5TtsLoader, LoadedF5Tts},
    discovery::{default_f5_model_dir, resolve_f5_checkpoint_files, resolve_vocos_file},
    voices::{
        F5VoiceStoreConfig, handle_delete_f5tts_voice, handle_get_f5tts_voice_audio,
        handle_list_f5tts_voices, handle_save_f5tts_voice, list_f5tts_voices,
    },
};
use self::{
    actor::{F5SynthJob, validate_chunk_budget},
    discovery::{LoraSource, hash_bytes},
};

/// Parameters forwarded from `POST /v1/audio/speech` to the F5-TTS actor.
#[derive(Debug)]
pub struct F5SynthParams<'a> {
    /// Target text to synthesize.
    pub text: &'a str,
    /// Optional saved F5-TTS voice profile name.
    pub voice: Option<&'a str>,
    /// Optional inline reference WAV bytes for one-shot zero-shot cloning.
    pub ref_wav: Option<&'a [u8]>,
    /// Optional transcript corresponding to `ref_wav`.
    pub ref_text: Option<&'a str>,
    /// ODE NFE steps (`1..=64`, default `16`).
    pub steps: usize,
    /// Enable official F5-TTS EPSS step schedule (default `true`).
    pub use_epss: bool,
    /// Classifier-Free Guidance strength (`0.0..=6.0`, default `2.0`).
    pub cfg: f32,
    /// Number of final ODE steps to run conditional-only (`B=1`, default `0`).
    pub cfg_skip_tail: usize,
    /// TeaCache relative-L1 threshold (`0.0` disables; typical fast range `0.08..=0.16`).
    pub tea_cache_thresh: f32,
    /// Sway sampling coefficient (default `-1.0`).
    pub sway: f32,
    /// Speaking rate multiplier (`0.5..=2.0`, default `1.0`).
    pub speed: f32,
    /// Enable punctuation auto-chunking across long sentences (default `true`).
    pub auto_chunk: bool,
    /// Weighted character unit cap per chunk (default `70`).
    pub chunk_max_units: usize,
    /// Deterministic RNG seed.
    pub seed: u64,
    /// Output format (`"wav"` or `"pcm"`).
    pub format: &'a str,
}

/// Completed F5-TTS synthesis payload ready for HTTP response emission.
#[derive(Debug)]
pub struct F5SynthOutcome {
    /// MIME content type (`"audio/wav"` or `"audio/pcm"`).
    pub content_type: &'static str,
    /// File extension (`"wav"` or `"pcm"`).
    pub ext: &'static str,
    /// Encoded audio bytes.
    pub payload: Vec<u8>,
    /// Synthesis telemetry.
    pub stats: F5SynthStats,
}

fn f32_pcm_to_s16le(samples: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len().saturating_mul(2));
    for &sample in samples {
        let clamped = sample.clamp(-1.0, 1.0);
        #[allow(clippy::cast_possible_truncation)]
        let i16_val = (clamped * 32767.0).round() as i16;
        out.extend_from_slice(&i16_val.to_le_bytes());
    }
    out
}

async fn build_f5_job(
    handle: &F5TtsActorHandle,
    params: &F5SynthParams<'_>,
) -> Result<F5SynthJob, String> {
    if !(0.5..=2.0).contains(&params.speed) {
        return Err("`speed` must be in 0.5..=2.0 for F5-TTS".to_owned());
    }
    if !(0.0..=6.0).contains(&params.cfg) || !params.cfg.is_finite() {
        return Err("`cfg` must be finite and in 0.0..=6.0".to_owned());
    }
    if !params.sway.is_finite() {
        return Err("`sway` must be finite".to_owned());
    }
    if !params.tea_cache_thresh.is_finite() || !(0.0..=0.5).contains(&params.tea_cache_thresh) {
        return Err("`teaCacheThresh` must be finite and in 0.0..=0.5".to_owned());
    }
    let steps = params.steps.clamp(1, 64);
    let chunk_max_units = if params.chunk_max_units == 0 {
        DEFAULT_F5_CHUNK_MAX_UNITS
    } else {
        params.chunk_max_units.clamp(24, 300)
    };

    // Acquire a bounded admission permit BEFORE loading/decoding reference WAV and up to
    // 128 MiB of LoRA safetensors into memory so concurrent request bursts cannot exhaust RAM.
    let admission_permit = handle.acquire_admission().await?;

    let (ref_wav_24k, ref_hash, ref_text, lora) = if let Some(raw_wav) = params.ref_wav {
        let ref_txt = params
            .ref_text
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                "F5-TTS requires `refText` (or `promptText`) matching the uploaded reference WAV"
                    .to_owned()
            })?;
        if ref_txt.len() > MAX_REF_TEXT_BYTES {
            return Err(format!(
                "`refText` exceeds maximum length ({MAX_REF_TEXT_BYTES} bytes)"
            ));
        }
        let ref_txt = ref_txt.to_owned();
        let hash = hash_bytes(raw_wav);
        let raw_owned = raw_wav.to_vec();
        let (wav_24k, _) =
            tokio::task::spawn_blocking(move || decode_wav_bytes_24k_normalized(&raw_owned))
                .await
                .map_err(|e| format!("WAV decode worker failed: {e}"))?
                .map_err(|e| e.to_string())?;
        let default_lora = handle
            .default_lora()
            .cloned()
            .map(|(path, rank, alpha)| LoraSource::File { path, rank, alpha });
        (wav_24k, hash, ref_txt, default_lora)
    } else if let Some(voice_raw) = params.voice.map(str::trim).filter(|s| !s.is_empty()) {
        let vname = F5VoiceName::parse(voice_raw).map_err(|e| e.to_string())?;
        let voices_dir = handle.voices_dir().to_path_buf();
        let loaded = tokio::task::spawn_blocking(move || {
            let store = F5VoiceStore::open(voices_dir)?;
            let snap = store.load_snapshot(&vname)?;
            let hash = hash_bytes(&snap.ref_wav_bytes);
            let (wav_24k, _) = decode_wav_bytes_24k_normalized(&snap.ref_wav_bytes)?;
            let lora = snap.lora_bytes.map(|bytes| LoraSource::Bytes {
                hash: hash_bytes(&bytes),
                bytes: Arc::new(bytes),
                rank: snap.meta.lora_rank,
                alpha: snap.meta.lora_alpha,
            });
            Ok::<_, tensa_audio_train::AudioTrainError>((snap.meta.ref_text, wav_24k, hash, lora))
        })
        .await
        .map_err(|e| format!("voice load worker failed: {e}"))?
        .map_err(|e| e.to_string())?;
        let (ref_text, wav_24k, hash, lora) = loaded;
        (wav_24k, hash, ref_text, lora)
    } else {
        return Err(
            "F5-TTS requires either a saved `voice` profile or inline `refAudioBase64` + `refText`"
                .to_owned(),
        );
    };

    let ref_text_clean = normalize_ref_text(&ref_text);
    let est_ref_frames = (ref_wav_24k.len() / 256).max(1);
    let preview_chunks = if params.auto_chunk {
        chunk_f5_text(params.text, chunk_max_units)
    } else {
        vec![params.text.to_owned()]
    };
    validate_chunk_budget(
        &preview_chunks,
        est_ref_frames,
        &ref_text_clean,
        params.speed,
    )?;

    Ok(F5SynthJob {
        text: params.text.to_owned(),
        ref_wav_24k,
        ref_hash,
        ref_text,
        lora,
        steps,
        use_epss: params.use_epss,
        cfg: params.cfg,
        cfg_skip_tail: params.cfg_skip_tail.min(steps.saturating_sub(1)),
        tea_cache_thresh: params.tea_cache_thresh,
        sway: params.sway,
        speed: params.speed,
        auto_chunk: params.auto_chunk,
        chunk_max_units,
        seed: params.seed,
        _admission: Some(admission_permit),
    })
}

/// Executes one F5-TTS synthesis request via the GPU actor, resolving either inline reference
/// audio or a saved [`F5VoiceStore`] profile (with optional hot-swapped LoRA adapter).
///
/// # Errors
/// Returns a human-readable error message on missing reference audio, unknown voice, or GPU error.
pub async fn synthesize_f5tts(
    handle: &F5TtsActorHandle,
    params: F5SynthParams<'_>,
) -> Result<F5SynthOutcome, String> {
    let job = build_f5_job(handle, &params).await?;
    let (samples, stats) = handle.synthesize(job).await?;

    let (content_type, payload, ext) = if params.format == "pcm" {
        ("audio/pcm", f32_pcm_to_s16le(&samples), "pcm")
    } else {
        let wav = encode_wav_pcm16_24k_bytes(&samples).map_err(|e| e.to_string())?;
        ("audio/wav", wav, "wav")
    };
    Ok(F5SynthOutcome {
        content_type,
        ext,
        payload,
        stats,
    })
}

/// Starts sentence-chunked streaming F5-TTS synthesis returning incremental 24 kHz `f32` PCM
/// chunks for low-TTFA streaming playback.
///
/// # Errors
/// Returns a human-readable error message on invalid parameters, unknown voice, or worker stop.
pub async fn synthesize_f5tts_stream(
    handle: &F5TtsActorHandle,
    params: F5SynthParams<'_>,
) -> Result<mpsc::Receiver<F5StreamEvent>, String> {
    let job = build_f5_job(handle, &params).await?;
    handle.synthesize_stream(job).await
}

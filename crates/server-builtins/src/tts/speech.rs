//! OpenAI-compatible `POST /v1/audio/speech` dispatcher across F5-TTS, IndexTTS-2.5,
//! CosyVoice 3.0, and VoxCPM2, plus `POST /v1/audio/chunk-preview`.

#[cfg(feature = "cosyvoice3")]
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use axum::{
    Json,
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
};
#[cfg(feature = "cosyvoice3")]
use futures_util::StreamExt as _;
use serde::Deserialize;
#[cfg(feature = "cosyvoice3")]
use tensa_runtime::LoadedModel;
use tensa_server::{TensaServerState, routes::api_error};
use tensa_voxcpm::core::{
    StreamEvent, SynthesisRequest, VoiceName, VoicePrompt, VoiceStore,
    audio::encode_wav_pcm16_bytes,
    model::{MAX_INSTRUCT_BYTES, MAX_TEXT_BYTES},
    presets::find_preset,
    text::chunk_text,
};

use super::{LoadedVoxCpm, SpeechRequest, acquire_tts_lease, decode_optional_audio_b64};
#[cfg(feature = "cosyvoice3")]
use crate::media_common::pcm_stream_response;
use crate::media_common::{
    bad_request, f32_pcm_to_s16le, finalize_tts_response, pcm_event_stream_response,
};

fn merge_preset_instruct(preset_id: &str, current: Option<String>) -> Option<String> {
    let preset = find_preset(preset_id)?;
    Some(match current {
        Some(extra) if !extra.eq_ignore_ascii_case(preset.instruct) => {
            format!("{}, {extra}", preset.instruct)
        }
        _ => preset.instruct.to_owned(),
    })
}

/// `POST /v1/audio/speech` — OpenAI-compatible TTS + voice cloning endpoint.
pub(super) async fn handle_audio_speech(
    catalog: tensa_server::chat_catalog::Catalog,
    State(state): State<TensaServerState>,
    headers: HeaderMap,
    Json(req): Json<SpeechRequest>,
) -> Result<Response, Response> {
    let text = req.input.trim();
    if text.is_empty() || text.len() > MAX_TEXT_BYTES {
        return Err(bad_request(
            "invalid_input",
            format!("`input` must be non-empty and <= {MAX_TEXT_BYTES} bytes"),
        ));
    }
    if req
        .instruct
        .as_ref()
        .is_some_and(|i| i.len() > MAX_INSTRUCT_BYTES)
    {
        return Err(bad_request(
            "invalid_instruct",
            format!("`instruct` exceeds {MAX_INSTRUCT_BYTES} bytes"),
        ));
    }
    if !(0.25..=4.0).contains(&req.speed) {
        return Err(bad_request(
            "invalid_speed",
            "`speed` must be in 0.25..=4.0",
        ));
    }
    if !(-6.0..=6.0).contains(&req.pitch_semitones) {
        return Err(bad_request(
            "invalid_pitch",
            "`pitch_semitones` must be in -6.0..=6.0",
        ));
    }

    let ref_wav = decode_optional_audio_b64(req.ref_audio_base64.as_deref())?;
    let prompt_wav = decode_optional_audio_b64(req.prompt_audio_base64.as_deref())?;
    let emo_wav = decode_optional_audio_b64(req.emo_audio_base64.as_deref())?;

    let (model_id, lease) = acquire_tts_lease(
        &state,
        &headers,
        tensa_server::chat_catalog::requested_id(&catalog, req.model.as_deref()),
    )
    .await?;
    let save_artifact = req.save_artifact.unwrap_or(true);
    let format = req.response_format.trim().to_ascii_lowercase();

    #[cfg(feature = "f5tts")]
    if let Some(loaded_f5) = lease.downcast_ref::<crate::f5tts::LoadedF5Tts>() {
        let handle = loaded_f5.handle();
        let f5_params = crate::f5tts::F5SynthParams {
            text,
            voice: req.voice.as_deref(),
            ref_wav: ref_wav.as_deref().or(prompt_wav.as_deref()),
            ref_text: req.ref_text.as_deref().or(req.prompt_text.as_deref()),
            steps: req.inference_timesteps.unwrap_or(16),
            use_epss: req.use_epss.unwrap_or(true),
            cfg: req.cfg_value.unwrap_or(2.0),
            cfg_skip_tail: req.cfg_skip_tail.unwrap_or(0),
            tea_cache_thresh: req.tea_cache_thresh.unwrap_or(0.0),
            sway: req.sway.unwrap_or(-1.0),
            speed: req.speed,
            auto_chunk: req.auto_chunk.unwrap_or(true),
            chunk_max_units: req.chunk_max_units.unwrap_or(0),
            seed: req.seed.unwrap_or(42),
            format: &format,
        };
        if req.stream {
            let rx = crate::f5tts::synthesize_f5tts_stream(&handle, f5_params)
                .await
                .map_err(|err| bad_request("tts_failed", err))?;
            return Ok(pcm_event_stream_response(
                tensa_f5_tts::TARGET_SR,
                rx,
                lease,
                |ev| match ev {
                    crate::f5tts::F5StreamEvent::Chunk(s) => Some(Ok(f32_pcm_to_s16le(&s))),
                    crate::f5tts::F5StreamEvent::Error(e) => Some(Err(e)),
                    crate::f5tts::F5StreamEvent::Done => None,
                },
            ));
        }
        let outcome = crate::f5tts::synthesize_f5tts(&handle, f5_params)
            .await
            .map_err(|err| bad_request("tts_failed", err))?;
        drop(lease);

        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let duration_ms = (outcome.stats.duration_secs * 1000.0).round() as u64;
        let meta = serde_json::json!({
            "engine": "f5tts", "voice": req.voice, "hasLora": outcome.stats.has_lora,
            "steps": outcome.stats.steps, "chunks": outcome.stats.chunks,
            "cfg": req.cfg_value.unwrap_or(2.0), "speed": req.speed,
            "sampleRate": outcome.stats.sample_rate, "durationSecs": outcome.stats.duration_secs,
            "durationMs": duration_ms, "rtf": outcome.stats.rtf,
            "elapsedMs": outcome.stats.elapsed_ms,
        });
        return Ok(finalize_tts_response(
            &state,
            &model_id,
            text,
            save_artifact,
            outcome.content_type,
            outcome.ext,
            outcome.payload,
            meta,
            outcome.stats.sample_rate,
            duration_ms,
            outcome.stats.elapsed_ms,
            &[
                ("x-tensa-rtf", format!("{:.3}", outcome.stats.rtf)),
                ("x-tensa-chunks", outcome.stats.chunks.to_string()),
            ],
        )
        .await);
    }

    #[cfg(feature = "indextts")]
    if let Some(loaded_itts) = lease.downcast_ref::<crate::indextts::LoadedIndexTts>() {
        let engine = loaded_itts.engine();
        let params = req.to_indextts_params(text, ref_wav.as_deref(), emo_wav.as_deref(), &format);
        let outcome = crate::indextts::synthesize_indextts(&engine, params)
            .await
            .map_err(|err| bad_request("tts_failed", err))?;
        drop(lease);

        let meta = serde_json::json!({
            "engine": "indextts", "voice": req.voice, "language": req.language, "speed": req.speed,
            "sampleRate": outcome.sample_rate, "durationMs": outcome.duration_ms,
            "elapsedMs": outcome.elapsed_ms,
        });
        return Ok(finalize_tts_response(
            &state,
            &model_id,
            text,
            save_artifact,
            outcome.content_type,
            outcome.ext,
            outcome.payload,
            meta,
            outcome.sample_rate,
            outcome.duration_ms,
            outcome.elapsed_ms,
            &[],
        )
        .await);
    }

    #[cfg(feature = "cosyvoice3")]
    if let Some(loaded_cv3) = lease.downcast_ref::<crate::cosyvoice3::LoadedCosyVoice3>() {
        struct CancelOnDrop(Arc<AtomicBool>);
        impl Drop for CancelOnDrop {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }
        let map_cv3_err =
            |err: crate::cosyvoice3::CosyVoice3HttpError, bad_code: &'static str| match err {
                crate::cosyvoice3::CosyVoice3HttpError::BadRequest(m) => bad_request(bad_code, m),
                crate::cosyvoice3::CosyVoice3HttpError::Internal(m) => {
                    api_error(StatusCode::INTERNAL_SERVER_ERROR, "tts_failed", m)
                }
            };

        let handle = loaded_cv3.handle();
        let trim_opt = |v: &Option<String>| {
            v.as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
        };
        let voice_id = trim_opt(&req.voice);
        let instruct = trim_opt(&req.instruct);
        let sampling = req.top_k.map(|k| {
            let mut s = tensa_cosyvoice3::config::SamplingConfig::default();
            s.top_k = (k as usize).clamp(1, 256);
            s
        });
        let mut ref_audio_bytes = ref_wav.or(prompt_wav);
        let mut prompt_text = req.prompt_text.clone();
        if ref_audio_bytes.is_none()
            && let Some(ref vid) = voice_id
            && let Some((wav, saved_prompt)) =
                crate::cosyvoice3::load_voice_store_fallback(vid).await
        {
            ref_audio_bytes = Some(wav);
            prompt_text = prompt_text.or(saved_prompt);
        }
        let cv3_req = tensa_cosyvoice3::SynthesisRequest {
            text: text.to_owned(),
            voice_id,
            ref_audio_bytes,
            prompt_text,
            instruct: instruct.clone(),
            sampling,
            seed: req.seed.unwrap_or(1986),
        };
        let sample_rate = handle.sample_rate();
        let time_pitch = crate::cosyvoice3::CosyVoice3TimePitch {
            speed: req.speed,
            preserve_pitch: req.preserve_pitch,
            pitch_semitones: req.pitch_semitones,
        };
        let cancel = Arc::new(AtomicBool::new(false));

        if req.stream {
            let tp = time_pitch
                .into_processor(sample_rate)
                .map_err(|err| map_cv3_err(err, "invalid_speed"))?;
            let stream_rx = handle
                .synthesize_stream(cv3_req, Arc::clone(&cancel))
                .await
                .map_err(|err| api_error(StatusCode::INTERNAL_SERVER_ERROR, "tts_failed", err))?;
            let cancel_guard = CancelOnDrop(cancel);
            let byte_stream = futures_util::stream::unfold(
                (stream_rx, Some(lease), cancel_guard, Some(tp), false),
                |(mut rx, lease_guard, cancel_guard, mut tp_opt, finished)| async move {
                    if finished {
                        return None;
                    }
                    match rx.recv().await {
                        Some(tensa_cosyvoice3::StreamEvent::Chunk(chunk)) => {
                            let res = if let Some(ref mut tp) = tp_opt
                                && !tp.is_passthrough()
                            {
                                tp.push(&chunk.samples)
                                    .map(|p| f32_pcm_to_s16le(&p))
                                    .map_err(|e| std::io::Error::other(e.to_string()))
                            } else {
                                Ok(f32_pcm_to_s16le(&chunk.samples))
                            };
                            match res {
                                Ok(bytes) => Some((
                                    Ok(bytes),
                                    (rx, lease_guard, cancel_guard, tp_opt, false),
                                )),
                                Err(err) => {
                                    drop(lease_guard);
                                    Some((Err(err), (rx, None, cancel_guard, None, true)))
                                }
                            }
                        }
                        Some(tensa_cosyvoice3::StreamEvent::Error(err)) => {
                            drop(lease_guard);
                            Some((
                                Err(std::io::Error::other(err)),
                                (rx, None, cancel_guard, None, true),
                            ))
                        }
                        Some(tensa_cosyvoice3::StreamEvent::Done(_)) | None => {
                            drop(lease_guard);
                            if let Some(mut tp) = tp_opt.take()
                                && !tp.is_passthrough()
                            {
                                return match tp.finish() {
                                    Ok(tail) if !tail.is_empty() => Some((
                                        Ok(f32_pcm_to_s16le(&tail)),
                                        (rx, None, cancel_guard, None, true),
                                    )),
                                    Ok(_) => None,
                                    Err(err) => Some((
                                        Err(std::io::Error::other(err.to_string())),
                                        (rx, None, cancel_guard, None, true),
                                    )),
                                };
                            }
                            None
                        }
                        Some(_) => Some((
                            Ok(Vec::new()),
                            (rx, lease_guard, cancel_guard, tp_opt, false),
                        )),
                    }
                },
            )
            .boxed();
            return Ok(pcm_stream_response(sample_rate, byte_stream));
        }

        let _cancel_guard = CancelOnDrop(Arc::clone(&cancel));
        let outcome =
            crate::cosyvoice3::synthesize_cosyvoice3(&handle, cv3_req, &format, time_pitch, cancel)
                .await
                .map_err(|err| map_cv3_err(err, "tts_failed"))?;
        let peak_mb = loaded_cv3.memory_bytes() / (1024 * 1024);
        drop(lease);

        let meta = serde_json::json!({
            "engine": "cosyvoice3", "voice": req.voice, "instruct": instruct, "speed": req.speed,
            "pitchSemitones": req.pitch_semitones, "sampleRate": outcome.sample_rate,
            "durationMs": outcome.duration_ms, "elapsedMs": outcome.elapsed_ms,
            "rtf": outcome.rtf, "speechTokens": outcome.speech_tokens,
        });
        #[allow(clippy::cast_precision_loss)]
        let mut extra = vec![
            ("x-cosyvoice3-rtf", format!("{:.3}", outcome.rtf)),
            (
                "x-cosyvoice3-duration-secs",
                format!("{:.2}", outcome.duration_ms as f64 / 1000.0),
            ),
            ("x-cosyvoice3-tokens", outcome.speech_tokens.to_string()),
        ];
        if peak_mb > 0 {
            extra.push(("x-cosyvoice3-peak-memory-mb", peak_mb.to_string()));
        }
        return Ok(finalize_tts_response(
            &state,
            &model_id,
            text,
            save_artifact,
            outcome.content_type,
            outcome.ext,
            outcome.payload,
            meta,
            outcome.sample_rate,
            outcome.duration_ms,
            outcome.elapsed_ms,
            &extra,
        )
        .await);
    }

    let _ = emo_wav;
    if !(0.5..=2.0).contains(&req.speed) {
        return Err(bad_request(
            "invalid_speed",
            "`speed` must be in 0.5..=2.0 for VoxCPM2",
        ));
    }
    let Some(loaded_vox) = lease.downcast_ref::<LoadedVoxCpm>() else {
        return Err(api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "wrong_model_type",
            format!("model `{model_id}` is not a supported TTS engine"),
        ));
    };
    let handle = loaded_vox.handle();

    let mut resolved_instruct = req
        .instruct
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let mut voice_prompt = VoicePrompt::from_wav_bytes(
        ref_wav.as_deref(),
        prompt_wav.as_deref(),
        req.prompt_text.clone(),
        req.trim_silence_vad.unwrap_or(true),
    )
    .map_err(|err| bad_request("invalid_voice_audio", err.to_string()))?;

    if let Some(preset_id) = req
        .preset
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        && let Some(merged) = merge_preset_instruct(preset_id, resolved_instruct.clone())
    {
        resolved_instruct = Some(merged);
    }
    if voice_prompt.is_none()
        && let Some(voice_id) = req
            .voice
            .as_deref()
            .map(str::trim)
            .filter(|v| !v.is_empty())
    {
        if let Some(merged) = merge_preset_instruct(voice_id, resolved_instruct.clone()) {
            resolved_instruct = Some(merged);
        } else if let Ok(vname) = VoiceName::parse(voice_id)
            && let Ok(Ok(Ok((vp, default_inst)))) = tokio::task::spawn_blocking(move || {
                VoiceStore::open(VoiceStore::default_dir())
                    .map(|store| store.load_for_synthesis(&vname))
            })
            .await
        {
            voice_prompt = vp;
            resolved_instruct = resolved_instruct.or(default_inst);
        }
    }

    let mut synth = SynthesisRequest::builder()
        .text(text.to_owned())
        .speed(req.speed)
        .preserve_pitch(req.preserve_pitch)
        .pitch_semitones(req.pitch_semitones)
        .cfg_value(req.cfg_value.unwrap_or(2.0).clamp(0.5, 6.0))
        .inference_timesteps(req.inference_timesteps.unwrap_or(10).clamp(1, 50))
        .use_cfg_zero_star(req.use_cfg_zero_star.unwrap_or(true))
        .temperature(req.temperature.unwrap_or(1.0).clamp(0.1, 2.0))
        .max_tokens(req.max_tokens.unwrap_or(2000).clamp(10, 8192))
        .auto_chunk(req.auto_chunk.unwrap_or(true))
        .chunk_max_units(req.chunk_max_units.unwrap_or(180).clamp(40, 1000))
        .stream_chunk_patches(req.stream_chunk_patches.unwrap_or(2).clamp(1, 8))
        .normalize_text(req.normalize_text.unwrap_or(true))
        .retry_badcase(req.retry_badcase.unwrap_or(true))
        .build();
    synth.instruct = resolved_instruct.clone();
    synth.voice_prompt = voice_prompt;
    synth.seed = req.seed;

    let sample_rate = handle.sample_rate();
    if req.stream {
        let rx = handle
            .synthesize_stream(synth)
            .await
            .map_err(|err| api_error(StatusCode::INTERNAL_SERVER_ERROR, "tts_failed", err))?;
        return Ok(pcm_event_stream_response(
            sample_rate,
            rx,
            lease,
            |ev| match ev {
                StreamEvent::Chunk(chunk) => Some(Ok(f32_pcm_to_s16le(&chunk.samples))),
                StreamEvent::Error(err) => Some(Err(err.to_string())),
                StreamEvent::Done(_) => None,
            },
        ));
    }

    let (samples, stats) = handle
        .synthesize(synth)
        .await
        .map_err(|err| api_error(StatusCode::INTERNAL_SERVER_ERROR, "tts_failed", err))?;
    drop(lease);

    let (content_type, payload, ext) = if format == "pcm" {
        ("audio/pcm", f32_pcm_to_s16le(&samples), "pcm")
    } else {
        let wav = encode_wav_pcm16_bytes(&samples, sample_rate).map_err(|err| {
            api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "wav_encode_failed",
                err.to_string(),
            )
        })?;
        ("audio/wav", wav, "wav")
    };

    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let duration_ms = (stats.audio_duration_secs * 1000.0).round() as u64;
    let elapsed_ms = u64::try_from(stats.elapsed.as_millis()).unwrap_or(u64::MAX);
    let meta = serde_json::json!({
        "engine": "voxcpm2", "voice": req.voice.or(req.preset), "instruct": resolved_instruct,
        "speed": req.speed, "pitchSemitones": req.pitch_semitones,
        "preservePitch": req.preserve_pitch, "sampleRate": sample_rate,
        "durationSecs": stats.audio_duration_secs, "rtf": stats.rtf,
        "ttfaMs": stats.ttfa.as_millis(), "elapsedMs": elapsed_ms,
        "patches": stats.audio_patches, "tokens": stats.text_tokens,
        "promptCacheHit": stats.prompt_cache_hit,
    });
    let extra = [
        ("x-voxcpm-rtf", format!("{:.3}", stats.rtf)),
        ("x-voxcpm-ttfa-ms", stats.ttfa.as_millis().to_string()),
        (
            "x-voxcpm-duration-secs",
            format!("{:.2}", stats.audio_duration_secs),
        ),
        (
            "x-voxcpm-peak-memory-mb",
            format!("{:.1}", stats.peak_memory_bytes as f64 / (1024.0 * 1024.0)),
        ),
        ("x-voxcpm-patches", stats.audio_patches.to_string()),
        ("x-voxcpm-tokens", stats.text_tokens.to_string()),
        (
            "x-voxcpm-prompt-cache-hit",
            stats.prompt_cache_hit.to_string(),
        ),
    ];
    Ok(finalize_tts_response(
        &state,
        handle.model_id(),
        text,
        save_artifact,
        content_type,
        ext,
        payload,
        meta,
        sample_rate,
        duration_ms,
        elapsed_ms,
        &extra,
    )
    .await)
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct ChunkPreviewRequest {
    text: String,
    #[serde(default, alias = "chunk_max_units")]
    chunk_max_units: Option<usize>,
}

/// `POST /v1/audio/chunk-preview` — previews VoxCPM2 punctuation-aware long-text chunking.
pub(super) async fn handle_chunk_preview(
    Json(req): Json<ChunkPreviewRequest>,
) -> impl IntoResponse {
    let max_units = req.chunk_max_units.unwrap_or(180).clamp(40, 1000);
    let chunks = chunk_text(req.text.trim(), max_units);
    Json(serde_json::json!({ "chunks": chunks, "chunkMaxUnits": max_units }))
}

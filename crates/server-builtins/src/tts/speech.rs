//! OpenAI-compatible `POST /v1/audio/speech` dispatcher across F5-TTS, IndexTTS-2.5,
//! CosyVoice 3.0, and VoxCPM2, plus `POST /v1/audio/chunk-preview`.

#[cfg(feature = "cosyvoice3")]
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use axum::{
    Json,
    body::Body,
    extract::State,
    http::{HeaderMap, HeaderValue, StatusCode, header},
    response::{IntoResponse, Response},
};
use futures_util::StreamExt as _;
use serde::Deserialize;
#[cfg(feature = "cosyvoice3")]
use tensa_runtime::LoadedModel;
use tensa_runtime::ModelCapability;
use tensa_server::{TensaServerState, routes::api_error};
use tensa_voxcpm::core::{
    StreamEvent, SynthesisRequest, VoiceName, VoicePrompt, VoiceStore,
    audio::encode_wav_pcm16_bytes,
    model::{MAX_INSTRUCT_BYTES, MAX_TEXT_BYTES},
    presets::find_preset,
    text::chunk_text,
};

use super::{
    LoadedVoxCpm, SpeechRequest, acquire_tts_lease, decode_optional_audio_b64, f32_pcm_to_s16le,
};

/// `POST /v1/audio/speech` — OpenAI-compatible TTS + voice cloning endpoint.
pub(super) async fn handle_audio_speech(
    catalog: tensa_server::chat_catalog::Catalog,
    State(state): State<TensaServerState>,
    headers: HeaderMap,
    Json(req): Json<SpeechRequest>,
) -> Response {
    let text = req.input.trim();
    if text.is_empty() || text.len() > MAX_TEXT_BYTES {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_input",
            format!("`input` must be non-empty and <= {MAX_TEXT_BYTES} bytes"),
        );
    }
    if let Some(ref inst) = req.instruct
        && inst.len() > MAX_INSTRUCT_BYTES
    {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_instruct",
            format!("`instruct` exceeds {MAX_INSTRUCT_BYTES} bytes"),
        );
    }
    if !(0.25..=4.0).contains(&req.speed) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_speed",
            "`speed` must be in 0.25..=4.0",
        );
    }
    if !(-6.0..=6.0).contains(&req.pitch_semitones) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_pitch",
            "`pitch_semitones` must be in -6.0..=6.0",
        );
    }

    let ref_wav = match decode_optional_audio_b64(req.ref_audio_base64.as_deref()) {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    let prompt_wav = match decode_optional_audio_b64(req.prompt_audio_base64.as_deref()) {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    let emo_wav = match decode_optional_audio_b64(req.emo_audio_base64.as_deref()) {
        Ok(b) => b,
        Err(resp) => return resp,
    };

    let (model_id, lease) = match acquire_tts_lease(
        &state,
        &headers,
        tensa_server::chat_catalog::requested_id(&catalog, req.model.as_deref()),
    )
    .await
    {
        Ok(pair) => pair,
        Err(resp) => return resp,
    };

    #[cfg(feature = "f5tts")]
    if let Some(loaded_f5) = lease.downcast_ref::<crate::f5tts::LoadedF5Tts>() {
        let handle = loaded_f5.handle();
        let format = req.response_format.trim().to_ascii_lowercase();
        let inline_ref_text = req.ref_text.as_deref().or(req.prompt_text.as_deref());
        let f5_params = crate::f5tts::F5SynthParams {
            text,
            voice: req.voice.as_deref(),
            ref_wav: ref_wav.as_deref().or(prompt_wav.as_deref()),
            ref_text: inline_ref_text,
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
            let stream_rx = match crate::f5tts::synthesize_f5tts_stream(&handle, f5_params).await {
                Ok(rx) => rx,
                Err(err) => return api_error(StatusCode::BAD_REQUEST, "tts_failed", err),
            };
            let byte_stream = futures_util::stream::unfold(
                (stream_rx, Some(lease)),
                |(mut rx, lease_guard)| async move {
                    match rx.recv().await {
                        Some(crate::f5tts::F5StreamEvent::Chunk(samples)) => {
                            let bytes = f32_pcm_to_s16le(&samples);
                            Some((Ok::<_, std::io::Error>(bytes), (rx, lease_guard)))
                        }
                        Some(crate::f5tts::F5StreamEvent::Error(err)) => {
                            drop(lease_guard);
                            Some((Err(std::io::Error::other(err)), (rx, None)))
                        }
                        Some(crate::f5tts::F5StreamEvent::Done) | None => {
                            drop(lease_guard);
                            None
                        }
                    }
                },
            )
            .boxed();

            let sr = tensa_f5_tts::TARGET_SR;
            let mut resp = Response::new(Body::from_stream(byte_stream));
            if let Ok(ct) =
                HeaderValue::from_str(&format!("audio/pcm; rate={sr}; channels=1; format=s16le"))
            {
                resp.headers_mut().insert(header::CONTENT_TYPE, ct);
            }
            if let Ok(sr_hdr) = HeaderValue::from_str(&sr.to_string()) {
                resp.headers_mut().insert("x-audio-sample-rate", sr_hdr);
            }
            return resp;
        }
        let outcome = match crate::f5tts::synthesize_f5tts(&handle, f5_params).await {
            Ok(out) => out,
            Err(err) => return api_error(StatusCode::BAD_REQUEST, "tts_failed", err),
        };
        drop(lease);

        let duration_ms = (outcome.stats.duration_secs * 1000.0).round() as u64;
        let artifact_id = if outcome.ext == "wav" && req.save_artifact.unwrap_or(true) {
            let preview: String = text.chars().take(120).collect();
            let meta_json = serde_json::json!({
                "engine": "f5tts",
                "voice": req.voice,
                "hasLora": outcome.stats.has_lora,
                "steps": outcome.stats.steps,
                "chunks": outcome.stats.chunks,
                "cfg": req.cfg_value.unwrap_or(2.0),
                "speed": req.speed,
                "sampleRate": outcome.stats.sample_rate,
                "durationSecs": outcome.stats.duration_secs,
                "durationMs": duration_ms,
                "rtf": outcome.stats.rtf,
                "elapsedMs": outcome.stats.elapsed_ms,
            });
            state
                .artifacts
                .put_bytes_with_metadata(
                    ModelCapability::Tts,
                    &model_id,
                    outcome.content_type,
                    outcome.ext,
                    &preview,
                    &outcome.payload,
                    Some(meta_json),
                )
                .await
                .ok()
                .map(|meta| meta.id)
        } else {
            None
        };

        let mut resp = (
            [(header::CONTENT_TYPE, outcome.content_type)],
            outcome.payload,
        )
            .into_response();
        if let Ok(sr) = HeaderValue::from_str(&outcome.stats.sample_rate.to_string()) {
            resp.headers_mut().insert("x-audio-sample-rate", sr);
        }
        if let Ok(dur) = HeaderValue::from_str(&duration_ms.to_string()) {
            resp.headers_mut().insert("x-tensa-duration-ms", dur);
        }
        if let Ok(elapsed) = HeaderValue::from_str(&outcome.stats.elapsed_ms.to_string()) {
            resp.headers_mut().insert("x-tensa-elapsed-ms", elapsed);
        }
        if let Ok(rtf) = HeaderValue::from_str(&format!("{:.3}", outcome.stats.rtf)) {
            resp.headers_mut().insert("x-tensa-rtf", rtf);
        }
        if let Ok(chunks) = HeaderValue::from_str(&outcome.stats.chunks.to_string()) {
            resp.headers_mut().insert("x-tensa-chunks", chunks);
        }
        if let Some(id) = artifact_id
            && let Ok(val) = HeaderValue::from_str(&id)
        {
            resp.headers_mut().insert("x-tensa-artifact-id", val);
        }
        return resp;
    }

    #[cfg(feature = "indextts")]
    if let Some(loaded_itts) = lease.downcast_ref::<crate::indextts::LoadedIndexTts>() {
        let engine = loaded_itts.engine();
        let format = req.response_format.trim().to_ascii_lowercase();
        let outcome = match crate::indextts::synthesize_indextts(
            &engine,
            crate::indextts::IndexTtsSynthParams {
                text,
                voice: req.voice.as_deref(),
                ref_wav: ref_wav.as_deref(),
                emo_wav: emo_wav.as_deref(),
                emo_vector: req.emo_vector,
                emo_spec: req.emo.as_deref(),
                emo_alpha: req.emo_alpha,
                speed: req.speed,
                paragraph_pause_ms: req.paragraph_pause_ms,
                sample_rate: req.sample_rate,
                continuity: req.continuity,
                temperature: req.temperature,
                top_k: req.top_k,
                seed: req.seed,
                greedy: req.greedy,
                language: req.language.as_deref(),
                format: &format,
            },
        )
        .await
        {
            Ok(out) => out,
            Err(err) => return api_error(StatusCode::BAD_REQUEST, "tts_failed", err),
        };
        drop(lease);

        let artifact_id = if outcome.ext == "wav" && req.save_artifact.unwrap_or(true) {
            let preview: String = text.chars().take(120).collect();
            let meta_json = serde_json::json!({
                "engine": "indextts",
                "voice": req.voice,
                "language": req.language,
                "speed": req.speed,
                "sampleRate": outcome.sample_rate,
                "durationMs": outcome.duration_ms,
                "elapsedMs": outcome.elapsed_ms,
            });
            state
                .artifacts
                .put_bytes_with_metadata(
                    ModelCapability::Tts,
                    &model_id,
                    outcome.content_type,
                    outcome.ext,
                    &preview,
                    &outcome.payload,
                    Some(meta_json),
                )
                .await
                .ok()
                .map(|meta| meta.id)
        } else {
            None
        };

        let mut resp = (
            [(header::CONTENT_TYPE, outcome.content_type)],
            outcome.payload,
        )
            .into_response();
        if let Ok(sr) = HeaderValue::from_str(&outcome.sample_rate.to_string()) {
            resp.headers_mut().insert("x-audio-sample-rate", sr);
        }
        if let Ok(dur) = HeaderValue::from_str(&outcome.duration_ms.to_string()) {
            resp.headers_mut().insert("x-tensa-duration-ms", dur);
        }
        if let Ok(elapsed) = HeaderValue::from_str(&outcome.elapsed_ms.to_string()) {
            resp.headers_mut().insert("x-tensa-elapsed-ms", elapsed);
        }
        if let Some(id) = artifact_id
            && let Ok(val) = HeaderValue::from_str(&id)
        {
            resp.headers_mut().insert("x-tensa-artifact-id", val);
        }
        return resp;
    }

    #[cfg(feature = "cosyvoice3")]
    if let Some(loaded_cv3) = lease.downcast_ref::<crate::cosyvoice3::LoadedCosyVoice3>() {
        struct CancelOnDrop(Arc<AtomicBool>);
        impl Drop for CancelOnDrop {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }

        let handle = loaded_cv3.handle();
        let voice_id = req
            .voice
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let instruct = req
            .instruct
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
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
            if prompt_text.is_none() {
                prompt_text = saved_prompt;
            }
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

        if req.stream {
            let time_pitch_proc = match time_pitch.into_processor(sample_rate) {
                Ok(tp) => tp,
                Err(crate::cosyvoice3::CosyVoice3HttpError::BadRequest(err)) => {
                    return api_error(StatusCode::BAD_REQUEST, "invalid_speed", err);
                }
                Err(crate::cosyvoice3::CosyVoice3HttpError::Internal(err)) => {
                    return api_error(StatusCode::INTERNAL_SERVER_ERROR, "tts_failed", err);
                }
            };
            let cancel = Arc::new(AtomicBool::new(false));
            let stream_rx = match handle.synthesize_stream(cv3_req, Arc::clone(&cancel)).await {
                Ok(rx) => rx,
                Err(err) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, "tts_failed", err),
            };
            let cancel_guard = CancelOnDrop(cancel);
            let byte_stream = futures_util::stream::unfold(
                (
                    stream_rx,
                    Some(lease),
                    cancel_guard,
                    Some(time_pitch_proc),
                    false,
                ),
                |(mut rx, lease_guard, cancel_guard, mut tp_opt, finished)| async move {
                    if finished {
                        return None;
                    }
                    match rx.recv().await {
                        Some(tensa_cosyvoice3::StreamEvent::Chunk(chunk)) => {
                            let bytes = if let Some(ref mut tp) = tp_opt
                                && !tp.is_passthrough()
                            {
                                match tp.push(&chunk.samples) {
                                    Ok(processed) => f32_pcm_to_s16le(&processed),
                                    Err(err) => {
                                        drop(lease_guard);
                                        return Some((
                                            Err(std::io::Error::other(err.to_string())),
                                            (rx, None, cancel_guard, None, true),
                                        ));
                                    }
                                }
                            } else {
                                f32_pcm_to_s16le(&chunk.samples)
                            };
                            Some((
                                Ok::<_, std::io::Error>(bytes),
                                (rx, lease_guard, cancel_guard, tp_opt, false),
                            ))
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
                                match tp.finish() {
                                    Ok(tail) if !tail.is_empty() => {
                                        return Some((
                                            Ok::<_, std::io::Error>(f32_pcm_to_s16le(&tail)),
                                            (rx, None, cancel_guard, None, true),
                                        ));
                                    }
                                    Ok(_) => {}
                                    Err(err) => {
                                        return Some((
                                            Err(std::io::Error::other(err.to_string())),
                                            (rx, None, cancel_guard, None, true),
                                        ));
                                    }
                                }
                            }
                            None
                        }
                        Some(_) => Some((
                            Ok::<_, std::io::Error>(Vec::new()),
                            (rx, lease_guard, cancel_guard, tp_opt, false),
                        )),
                    }
                },
            )
            .boxed();

            let mut resp = Response::new(Body::from_stream(byte_stream));
            if let Ok(ct) = HeaderValue::from_str(&format!(
                "audio/pcm; rate={sample_rate}; channels=1; format=s16le"
            )) {
                resp.headers_mut().insert(header::CONTENT_TYPE, ct);
            }
            if let Ok(sr) = HeaderValue::from_str(&sample_rate.to_string()) {
                resp.headers_mut().insert("x-audio-sample-rate", sr);
            }
            return resp;
        }

        let format = req.response_format.trim().to_ascii_lowercase();
        let cancel = Arc::new(AtomicBool::new(false));
        let _cancel_guard = CancelOnDrop(Arc::clone(&cancel));
        let outcome = match crate::cosyvoice3::synthesize_cosyvoice3(
            &handle, cv3_req, &format, time_pitch, cancel,
        )
        .await
        {
            Ok(out) => out,
            Err(crate::cosyvoice3::CosyVoice3HttpError::BadRequest(err)) => {
                return api_error(StatusCode::BAD_REQUEST, "tts_failed", err);
            }
            Err(crate::cosyvoice3::CosyVoice3HttpError::Internal(err)) => {
                return api_error(StatusCode::INTERNAL_SERVER_ERROR, "tts_failed", err);
            }
        };
        let peak_mb = loaded_cv3.memory_bytes() / (1024 * 1024);
        drop(lease);

        let artifact_id = if outcome.ext == "wav" && req.save_artifact.unwrap_or(true) {
            let preview: String = text.chars().take(120).collect();
            let meta_json = serde_json::json!({
                "engine": "cosyvoice3",
                "voice": req.voice,
                "instruct": instruct,
                "speed": req.speed,
                "pitchSemitones": req.pitch_semitones,
                "sampleRate": outcome.sample_rate,
                "durationMs": outcome.duration_ms,
                "elapsedMs": outcome.elapsed_ms,
                "rtf": outcome.rtf,
                "speechTokens": outcome.speech_tokens,
            });
            state
                .artifacts
                .put_bytes_with_metadata(
                    ModelCapability::Tts,
                    &model_id,
                    outcome.content_type,
                    outcome.ext,
                    &preview,
                    &outcome.payload,
                    Some(meta_json),
                )
                .await
                .ok()
                .map(|meta| meta.id)
        } else {
            None
        };

        let mut resp = (
            [(header::CONTENT_TYPE, outcome.content_type)],
            outcome.payload,
        )
            .into_response();
        if let Ok(sr) = HeaderValue::from_str(&outcome.sample_rate.to_string()) {
            resp.headers_mut().insert("x-audio-sample-rate", sr);
        }
        if let Ok(dur) = HeaderValue::from_str(&outcome.duration_ms.to_string()) {
            resp.headers_mut().insert("x-tensa-duration-ms", dur);
        }
        if let Ok(elapsed) = HeaderValue::from_str(&outcome.elapsed_ms.to_string()) {
            resp.headers_mut().insert("x-tensa-elapsed-ms", elapsed);
        }
        if let Ok(rtf) = HeaderValue::from_str(&format!("{:.3}", outcome.rtf)) {
            resp.headers_mut().insert("x-cosyvoice3-rtf", rtf);
        }
        #[allow(clippy::cast_precision_loss)]
        if let Ok(dur_s) =
            HeaderValue::from_str(&format!("{:.2}", outcome.duration_ms as f64 / 1000.0))
        {
            resp.headers_mut()
                .insert("x-cosyvoice3-duration-secs", dur_s);
        }
        if let Ok(toks) = HeaderValue::from_str(&outcome.speech_tokens.to_string()) {
            resp.headers_mut().insert("x-cosyvoice3-tokens", toks);
        }
        if peak_mb > 0
            && let Ok(peak) = HeaderValue::from_str(&peak_mb.to_string())
        {
            resp.headers_mut()
                .insert("x-cosyvoice3-peak-memory-mb", peak);
        }
        if let Some(id) = artifact_id
            && let Ok(val) = HeaderValue::from_str(&id)
        {
            resp.headers_mut().insert("x-tensa-artifact-id", val);
        }
        return resp;
    }

    let _ = emo_wav;
    if !(0.5..=2.0).contains(&req.speed) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_speed",
            "`speed` must be in 0.5..=2.0 for VoxCPM2",
        );
    }
    let Some(loaded_vox) = lease.downcast_ref::<LoadedVoxCpm>() else {
        return api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "wrong_model_type",
            format!("model `{model_id}` is not a supported TTS engine"),
        );
    };
    let handle = loaded_vox.handle();

    let mut resolved_instruct = req
        .instruct
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let trim_vad = req.trim_silence_vad.unwrap_or(true);
    let mut voice_prompt = match VoicePrompt::from_wav_bytes(
        ref_wav.as_deref(),
        prompt_wav.as_deref(),
        req.prompt_text.clone(),
        trim_vad,
    ) {
        Ok(vp) => vp,
        Err(err) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_voice_audio",
                err.to_string(),
            );
        }
    };

    // Apply explicit `preset` (merging with additional `instruct` when both are provided).
    if let Some(preset_id) = req
        .preset
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        && let Some(preset) = find_preset(preset_id)
    {
        resolved_instruct = match resolved_instruct {
            Some(extra) if !extra.eq_ignore_ascii_case(preset.instruct) => {
                Some(format!("{}, {extra}", preset.instruct))
            }
            _ => Some(preset.instruct.to_owned()),
        };
    }

    // Resolve named voice (built-in preset or saved VoiceStore profile) when no inline WAV was
    // supplied.
    if voice_prompt.is_none()
        && let Some(voice_id) = req
            .voice
            .as_deref()
            .map(str::trim)
            .filter(|v| !v.is_empty())
    {
        if let Some(preset) = find_preset(voice_id) {
            resolved_instruct = match resolved_instruct {
                Some(extra) if !extra.eq_ignore_ascii_case(preset.instruct) => {
                    Some(format!("{}, {extra}", preset.instruct))
                }
                _ => Some(preset.instruct.to_owned()),
            };
        } else if let Ok(vname) = VoiceName::parse(voice_id)
            && let Ok(Ok(Ok((vp, default_inst)))) = tokio::task::spawn_blocking(move || {
                VoiceStore::open(VoiceStore::default_dir())
                    .map(|store| store.load_for_synthesis(&vname))
            })
            .await
        {
            voice_prompt = vp;
            if resolved_instruct.is_none() {
                resolved_instruct = default_inst;
            }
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
        let stream_rx = match handle.synthesize_stream(synth).await {
            Ok(rx) => rx,
            Err(err) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, "tts_failed", err),
        };
        let byte_stream = futures_util::stream::unfold(
            (stream_rx, Some(lease)),
            |(mut rx, lease_guard)| async move {
                match rx.recv().await {
                    Some(StreamEvent::Chunk(chunk)) => {
                        let bytes = f32_pcm_to_s16le(&chunk.samples);
                        Some((Ok::<_, std::io::Error>(bytes), (rx, lease_guard)))
                    }
                    Some(StreamEvent::Error(err)) => {
                        drop(lease_guard);
                        Some((Err(std::io::Error::other(err.to_string())), (rx, None)))
                    }
                    Some(StreamEvent::Done(_)) | None => {
                        drop(lease_guard);
                        None
                    }
                }
            },
        )
        .boxed();

        let mut resp = Response::new(Body::from_stream(byte_stream));
        if let Ok(ct) = HeaderValue::from_str(&format!(
            "audio/pcm; rate={sample_rate}; channels=1; format=s16le"
        )) {
            resp.headers_mut().insert(header::CONTENT_TYPE, ct);
        }
        if let Ok(sr) = HeaderValue::from_str(&sample_rate.to_string()) {
            resp.headers_mut().insert("x-audio-sample-rate", sr);
        }
        return resp;
    }

    let (samples, stats) = match handle.synthesize(synth).await {
        Ok(res) => res,
        Err(err) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, "tts_failed", err),
    };
    drop(lease);

    let format = req.response_format.trim().to_ascii_lowercase();
    let (content_type, payload, ext) = if format == "pcm" {
        ("audio/pcm", f32_pcm_to_s16le(&samples), "pcm")
    } else {
        match encode_wav_pcm16_bytes(&samples, sample_rate) {
            Ok(wav) => ("audio/wav", wav, "wav"),
            Err(err) => {
                return api_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "wav_encode_failed",
                    err.to_string(),
                );
            }
        }
    };

    let artifact_id = if ext == "wav" && req.save_artifact.unwrap_or(true) {
        let preview: String = text.chars().take(120).collect();
        let meta_json = serde_json::json!({
            "engine": "voxcpm2",
            "voice": req.voice.or(req.preset),
            "instruct": resolved_instruct,
            "speed": req.speed,
            "pitchSemitones": req.pitch_semitones,
            "preservePitch": req.preserve_pitch,
            "sampleRate": sample_rate,
            "durationSecs": stats.audio_duration_secs,
            "rtf": stats.rtf,
            "ttfaMs": stats.ttfa.as_millis(),
            "elapsedMs": stats.elapsed.as_millis(),
            "patches": stats.audio_patches,
            "tokens": stats.text_tokens,
            "promptCacheHit": stats.prompt_cache_hit,
        });
        state
            .artifacts
            .put_bytes_with_metadata(
                ModelCapability::Tts,
                handle.model_id(),
                content_type,
                ext,
                &preview,
                &payload,
                Some(meta_json),
            )
            .await
            .ok()
            .map(|meta| meta.id)
    } else {
        None
    };

    let mut resp = ([(header::CONTENT_TYPE, content_type)], payload).into_response();
    if let Ok(sr) = HeaderValue::from_str(&sample_rate.to_string()) {
        resp.headers_mut().insert("x-audio-sample-rate", sr);
    }
    if let Ok(dur) = HeaderValue::from_str(&format!("{:.0}", stats.audio_duration_secs * 1000.0)) {
        resp.headers_mut().insert("x-tensa-duration-ms", dur);
    }
    if let Ok(elapsed) = HeaderValue::from_str(&stats.elapsed.as_millis().to_string()) {
        resp.headers_mut().insert("x-tensa-elapsed-ms", elapsed);
    }
    if let Ok(rtf) = HeaderValue::from_str(&format!("{:.3}", stats.rtf)) {
        resp.headers_mut().insert("x-voxcpm-rtf", rtf);
    }
    if let Ok(ttfa) = HeaderValue::from_str(&stats.ttfa.as_millis().to_string()) {
        resp.headers_mut().insert("x-voxcpm-ttfa-ms", ttfa);
    }
    if let Ok(dur_s) = HeaderValue::from_str(&format!("{:.2}", stats.audio_duration_secs)) {
        resp.headers_mut().insert("x-voxcpm-duration-secs", dur_s);
    }
    if let Ok(peak) = HeaderValue::from_str(&format!(
        "{:.1}",
        stats.peak_memory_bytes as f64 / (1024.0 * 1024.0)
    )) {
        resp.headers_mut().insert("x-voxcpm-peak-memory-mb", peak);
    }
    if let Ok(patches) = HeaderValue::from_str(&stats.audio_patches.to_string()) {
        resp.headers_mut().insert("x-voxcpm-patches", patches);
    }
    if let Ok(tokens) = HeaderValue::from_str(&stats.text_tokens.to_string()) {
        resp.headers_mut().insert("x-voxcpm-tokens", tokens);
    }
    if let Ok(hit) = HeaderValue::from_str(if stats.prompt_cache_hit {
        "true"
    } else {
        "false"
    }) {
        resp.headers_mut().insert("x-voxcpm-prompt-cache-hit", hit);
    }
    if let Some(id) = artifact_id
        && let Ok(val) = HeaderValue::from_str(&id)
    {
        resp.headers_mut().insert("x-tensa-artifact-id", val);
    }
    resp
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

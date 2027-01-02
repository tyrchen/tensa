//! Post-training comparison, live adapter hot-mounting, HuggingFace Hub push, and offline
//! PEFT merge endpoints (`/v1/train/jobs/{id}/compare`, `/v1/train/mounted*`, `/v1/train/push`,
//! `/v1/train/merge`).
#![forbid(unsafe_code)]

use std::{
    path::{Path as FsPath, PathBuf},
    sync::Arc,
    time::Instant,
};

use axum::{
    Json,
    extract::{Path, State},
    response::{IntoResponse, Response},
};
use secrecy::SecretString;
use serde::{Deserialize, Serialize};
use tensa_core::Backend;
use tensa_lm_train::{
    BaseQuantMode, CausalLmInferenceEngine, CausalLmModel, ChatMessage, SamplingParams,
    merge_peft_to_safetensors, read_peft_adapter_metadata,
};
use tensa_server::TensaServerState;

use super::{
    manager::MountedAdapterSlot,
    types::{
        TrainApiError, parse_quant_mode, resolve_model_path_async, resolve_output_dir,
        validate_identifier,
    },
};
use crate::hf_hub::{DEFAULT_HF_ENDPOINT, PushHubOptions, push_to_hf_hub};

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct CompareJobRequest {
    prompt: String,
    max_new_tokens: Option<usize>,
    system_prompt: Option<String>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct CompareJobResponse {
    prompt: String,
    base_output: String,
    tuned_output: String,
    base_ms: u64,
    tuned_ms: u64,
}

/// `POST /v1/train/jobs/{id}/compare` — live side-by-side Base vs Fine-Tuned inference for any
/// new user prompt right inside Studio Step 4.
pub(super) async fn compare_train_job(
    State(state): State<TensaServerState>,
    Path(id): Path<String>,
    Json(req): Json<CompareJobRequest>,
) -> Response {
    if let Err(e) = validate_identifier(&id, "job id") {
        return e.into_response();
    }
    let prompt_text = req.prompt.trim().to_owned();
    if prompt_text.is_empty() || prompt_text.len() > 8192 {
        return TrainApiError::bad_request("`prompt` must be 1..=8192 bytes").into_response();
    }
    let max_new_tokens = req.max_new_tokens.unwrap_or(96).clamp(1, 512);

    let job_info = match crate::train_manager(&state).jobs.get(&id) {
        Some(entry) => match entry.value().state.read() {
            Ok(g) => g.clone(),
            Err(_) => {
                return TrainApiError::internal("job state lock poisoned".to_owned())
                    .into_response();
            }
        },
        None => {
            return TrainApiError::not_found(format!("training job `{id}` not found"))
                .into_response();
        }
    };
    if job_info.status != "completed" {
        return TrainApiError::bad_request(format!(
            "job `{id}` is `{}` — wait until it completes before side-by-side testing",
            job_info.status
        ))
        .into_response();
    }

    let model_dir = PathBuf::from(&job_info.model);
    let adapter_dir = PathBuf::from(&job_info.out_dir);
    let quant =
        parse_quant_mode(&job_info.quant, 64).unwrap_or(BaseQuantMode::Q4 { group_size: 64 });
    let effective_system = req
        .system_prompt
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or_else(|| read_peft_adapter_metadata(&adapter_dir).1);

    // Fast path: reuse the warm hot-mounted GPU inference engine when this exact model & adapter
    // are already resident in VRAM (sub-second comparison instead of a cold disk reload).
    let warm_slot = crate::train_manager(&state)
        .mounted
        .read()
        .ok()
        .and_then(|g| g.clone())
        .filter(|m| {
            m.model_dir == job_info.model
                && m.adapter_dir == job_info.out_dir
                && m.quant == job_info.quant
        });
    if let Some(slot) = warm_slot {
        let mut msgs = Vec::with_capacity(2);
        if let Some(sys) = effective_system {
            msgs.push(ChatMessage {
                role: "system".to_owned(),
                content: sys,
            });
        }
        msgs.push(ChatMessage {
            role: "user".to_owned(),
            content: prompt_text.clone(),
        });
        let t_base = Instant::now();
        let base_output = match slot
            .service
            .generate_chat_text(msgs.clone(), None, max_new_tokens, 0.0, 42)
            .await
        {
            Ok(s) => s,
            Err(e) => {
                return TrainApiError::internal(format!("base generation failed: {e}"))
                    .into_response();
            }
        };
        let base_ms = u64::try_from(t_base.elapsed().as_millis()).unwrap_or(u64::MAX);

        let t_tuned = Instant::now();
        let tuned_output = match slot
            .service
            .generate_chat_text(msgs, Some(slot.name.clone()), max_new_tokens, 0.0, 42)
            .await
        {
            Ok(s) => s,
            Err(e) => {
                return TrainApiError::internal(format!("tuned generation failed: {e}"))
                    .into_response();
            }
        };
        let tuned_ms = u64::try_from(t_tuned.elapsed().as_millis()).unwrap_or(u64::MAX);

        return Json(CompareJobResponse {
            prompt: prompt_text,
            base_output: base_output.trim().to_owned(),
            tuned_output: tuned_output.trim().to_owned(),
            base_ms,
            tuned_ms,
        })
        .into_response();
    }

    let Ok(permit) = Arc::clone(&crate::train_manager(&state).session_slots).try_acquire_owned()
    else {
        return TrainApiError::capacity("GPU training slot is currently busy; try again shortly")
            .into_response();
    };

    let res = tokio::task::spawn_blocking(move || -> Result<CompareJobResponse, String> {
        let _permit = permit;
        let backend =
            Arc::new(tensa::DefaultBackend::open().map_err(|e| format!("GPU init failed: {e}"))?);
        let model = Arc::new(
            CausalLmModel::load_with_quant(backend, &model_dir, quant)
                .map_err(|e| format!("model load failed: {e}"))?
                .with_system_prompt(effective_system.as_deref()),
        );
        let mut engine = CausalLmInferenceEngine::new(Arc::clone(&model), 2048)
            .map_err(|e| format!("inference engine init failed: {e}"))?;
        engine
            .register_adapter("tuned", &adapter_dir)
            .map_err(|e| format!("failed attaching trained adapter: {e}"))?;

        let prompt_ids = if model.chat_template().is_fallback()
            && model.chat_template().system_prompt().is_none()
        {
            model
                .tokenizer()
                .encode(prompt_text.as_str(), true)
                .map_err(|e| format!("prompt encoding failed: {e}"))?
                .get_ids()
                .to_vec()
        } else {
            let msgs = vec![ChatMessage {
                role: "user".to_owned(),
                content: prompt_text.clone(),
            }];
            engine
                .encode_chat_prompt(&msgs)
                .map_err(|e| format!("prompt encoding failed: {e}"))?
        };
        let params = SamplingParams {
            max_new_tokens,
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            stop_token_ids: model.config().eos_token_ids.clone(),
        };

        let t_base = Instant::now();
        let mut base_output = String::new();
        let _ = engine
            .generate_stream(&prompt_ids, &params, None, None, 42, |_, delta| {
                base_output.push_str(delta);
                true
            })
            .map_err(|e| format!("base generation failed: {e}"))?;
        let base_ms = u64::try_from(t_base.elapsed().as_millis()).unwrap_or(u64::MAX);

        let t_tuned = Instant::now();
        let mut tuned_output = String::new();
        let _ = engine
            .generate_stream(&prompt_ids, &params, Some("tuned"), None, 42, |_, delta| {
                tuned_output.push_str(delta);
                true
            })
            .map_err(|e| format!("tuned generation failed: {e}"))?;
        let tuned_ms = u64::try_from(t_tuned.elapsed().as_millis()).unwrap_or(u64::MAX);

        Ok(CompareJobResponse {
            prompt: prompt_text,
            base_output: base_output.trim().to_owned(),
            tuned_output: tuned_output.trim().to_owned(),
            base_ms,
            tuned_ms,
        })
    })
    .await;

    match res {
        Ok(Ok(cmp)) => Json(cmp).into_response(),
        Ok(Err(e)) => TrainApiError::internal(e).into_response(),
        Err(e) => TrainApiError::internal(format!("compare worker panicked: {e}")).into_response(),
    }
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct MountJobAdapterRequest {
    pub(super) name: Option<String>,
}

/// `POST /v1/train/jobs/{id}/mount` — hot-mounts a completed training job's PEFT LoRA adapter for
/// instant multi-turn live chat without needing `--lm-model` at server startup or any restart.
#[allow(clippy::too_many_lines)]
pub(super) async fn mount_train_job_adapter(
    State(state): State<TensaServerState>,
    Path(id): Path<String>,
    Json(req): Json<MountJobAdapterRequest>,
) -> Response {
    if let Err(e) = validate_identifier(&id, "job id") {
        return e.into_response();
    }
    let name = req
        .name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("quick-ft")
        .to_owned();
    if let Err(e) = validate_identifier(&name, "adapter name") {
        return e.into_response();
    }

    let job_info = match crate::train_manager(&state).jobs.get(&id) {
        Some(entry) => match entry.value().state.read() {
            Ok(g) => g.clone(),
            Err(_) => {
                return TrainApiError::internal("job state lock poisoned".to_owned())
                    .into_response();
            }
        },
        None => {
            return TrainApiError::not_found(format!("training job `{id}` not found"))
                .into_response();
        }
    };
    if job_info.status != "completed" {
        return TrainApiError::bad_request(format!(
            "job `{id}` is `{}` — wait until training completes before mounting",
            job_info.status
        ))
        .into_response();
    }

    let model_dir = PathBuf::from(&job_info.model);
    let adapter_dir = PathBuf::from(&job_info.out_dir);
    let quant_mode =
        parse_quant_mode(&job_info.quant, 64).unwrap_or(BaseQuantMode::Q4 { group_size: 64 });

    if let Some(svc) = crate::causal_lm_service(&state) {
        let _ = svc
            .register_adapter_dir(name.clone(), adapter_dir.clone())
            .await;
    }

    let existing = crate::train_manager(&state)
        .mounted
        .read()
        .ok()
        .and_then(|g| g.clone())
        .filter(|m| m.model_dir == job_info.model && m.quant == job_info.quant);

    let slot_res = if let Some(mut slot) = existing {
        slot.service
            .register_adapter_dir(name.clone(), adapter_dir.clone())
            .await
            .map(|_| {
                slot.name = name.clone();
                slot.adapter_dir = job_info.out_dir.clone();
                slot
            })
    } else {
        if let Ok(mut g) = crate::train_manager(&state).mounted.write() {
            *g = None;
        }
        let reclaimed_inference = state.models.unload_all_idle().await;
        if reclaimed_inference > 0 {
            tracing::info!(
                reclaimed_inference,
                "unloaded idle inference models before hot-mounting trained LoRA adapter"
            );
        }
        let cfg = crate::causal_lm::CausalLmServiceConfig {
            model_id: name.clone(),
            model_dir,
            quant: quant_mode,
            adapters: vec![(name.clone(), adapter_dir)],
            cartridges: Vec::new(),
            routers: Vec::new(),
            allowed_artifact_root: crate::train_manager(&state)
                .config
                .allowed_output_root
                .clone(),
        };
        let model_str = job_info.model.clone();
        let out_str = job_info.out_dir.clone();
        let quant_str = job_info.quant.clone();
        let adapter_name = name.clone();
        tokio::task::spawn_blocking(move || -> Result<MountedAdapterSlot, String> {
            let backend = Arc::new(
                tensa::DefaultBackend::open().map_err(|e| format!("GPU init failed: {e}"))?,
            );
            let service = crate::causal_lm::CausalLmService::spawn(backend, cfg)?;
            Ok(MountedAdapterSlot {
                name: adapter_name,
                model_dir: model_str,
                adapter_dir: out_str,
                quant: quant_str,
                service,
            })
        })
        .await
        .map_err(|e| format!("mount worker panicked: {e}"))
        .and_then(|r| r)
    };

    match slot_res {
        Ok(slot) => {
            let resp = serde_json::json!({
                "mounted": true,
                "name": slot.name,
                "modelId": format!("lora:{}", slot.name),
                "baseModelId": format!("lora:{}:base", slot.name),
                "model": slot.model_dir,
                "adapterDir": slot.adapter_dir,
                "quant": slot.quant,
                "endpoint": "/v1/chat/completions",
            });
            if let Ok(mut g) = crate::train_manager(&state).mounted.write() {
                *g = Some(slot);
            }
            Json(resp).into_response()
        }
        Err(e) => TrainApiError::bad_request(format!("mount failed: {e}")).into_response(),
    }
}

/// `GET /v1/train/mounted` — returns metadata about the currently hot-mounted LoRA adapter.
pub(super) async fn get_mounted_adapter(State(state): State<TensaServerState>) -> Response {
    let info = crate::train_manager(&state)
        .mounted
        .read()
        .ok()
        .and_then(|g| {
            g.as_ref().map(|m| {
                serde_json::json!({
                    "name": m.name,
                    "modelId": format!("lora:{}", m.name),
                    "baseModelId": format!("lora:{}:base", m.name),
                    "model": m.model_dir,
                    "adapterDir": m.adapter_dir,
                    "quant": m.quant,
                })
            })
        });
    Json(serde_json::json!({ "mounted": info })).into_response()
}

/// `DELETE /v1/train/mounted` — unmounts the live adapter and releases GPU memory immediately.
pub(super) async fn unmount_live_adapter(State(state): State<TensaServerState>) -> Response {
    if let Ok(mut g) = crate::train_manager(&state).mounted.write() {
        *g = None;
    }
    let reclaimed_inference = state.models.unload_all_idle().await;
    if reclaimed_inference > 0 {
        tracing::info!(
            reclaimed_inference,
            "unloaded idle inference models before launching local training job"
        );
    }
    Json(serde_json::json!({ "unmounted": true })).into_response()
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct MountedChatMessage {
    role: String,
    content: String,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct MountedChatRequest {
    messages: Vec<MountedChatMessage>,
    #[serde(default = "default_true_flag")]
    use_adapter: bool,
    max_new_tokens: Option<usize>,
    temperature: Option<f32>,
    system_prompt: Option<String>,
}

const fn default_true_flag() -> bool {
    true
}

/// `POST /v1/train/mounted/chat` — runs an instant multi-turn chat turn against the hot-mounted
/// LoRA adapter (or its frozen Base model when `useAdapter: false`).
pub(super) async fn chat_with_mounted_adapter(
    State(state): State<TensaServerState>,
    Json(req): Json<MountedChatRequest>,
) -> Response {
    if req.messages.is_empty() || req.messages.len() > 64 {
        return TrainApiError::bad_request("`messages` must contain 1..=64 turns").into_response();
    }
    let Some(slot) = crate::train_manager(&state)
        .mounted
        .read()
        .ok()
        .and_then(|g| g.clone())
    else {
        return TrainApiError::not_found(
            "no fine-tuned adapter is currently mounted — click Mount Live first".to_owned(),
        )
        .into_response();
    };
    let mut msgs: Vec<ChatMessage> = req
        .messages
        .into_iter()
        .map(|m| ChatMessage {
            role: m.role,
            content: m.content,
        })
        .collect();
    if !msgs.first().is_some_and(|m| m.role == "system") {
        let sys = req
            .system_prompt
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .or_else(|| read_peft_adapter_metadata(FsPath::new(&slot.adapter_dir)).1);
        if let Some(s) = sys {
            msgs.insert(
                0,
                ChatMessage {
                    role: "system".to_owned(),
                    content: s,
                },
            );
        }
    }
    let adapter = req.use_adapter.then(|| slot.name.clone());
    let max_new = req.max_new_tokens.unwrap_or(160).clamp(1, 1024);
    let temp = req.temperature.unwrap_or(0.2).clamp(0.0, 2.0);
    let t0 = Instant::now();
    match slot
        .service
        .generate_chat_text(msgs, adapter, max_new, temp, 42)
        .await
    {
        Ok(reply) => {
            let latency_ms = u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX);
            Json(serde_json::json!({
                "reply": reply.trim(),
                "latencyMs": latency_ms,
                "usingAdapter": req.use_adapter,
                "adapterName": slot.name,
            }))
            .into_response()
        }
        Err(e) => {
            TrainApiError::bad_request(format!("chat generation failed: {e}")).into_response()
        }
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct PushTrainArtifactRequest {
    path: String,
    repo_id: String,
    #[serde(default)]
    is_dataset: bool,
    #[serde(default)]
    private: bool,
    commit_message: Option<String>,
    /// Optional Hugging Face write token when `HF_TOKEN` is not set on the server process.
    token: Option<String>,
}

/// `POST /v1/train/push` — one-click push of a trained PEFT adapter, merged model, or dataset to
/// Hugging Face Hub directly from Tensa Studio.
pub(super) async fn push_train_artifact(
    State(state): State<TensaServerState>,
    Json(req): Json<PushTrainArtifactRequest>,
) -> Response {
    let source_path = match resolve_output_dir(
        &req.path,
        "path",
        crate::train_manager(&state)
            .config
            .allowed_output_root
            .as_deref(),
        true,
    ) {
        Ok(p) => p,
        Err(e) => return e.into_response(),
    };
    let raw_token = req.token.filter(|t| !t.trim().is_empty()).or_else(|| {
        std::env::var("HF_TOKEN")
            .ok()
            .filter(|t| !t.trim().is_empty())
    });
    let Some(tok) = raw_token else {
        return TrainApiError::bad_request(
            "missing HuggingFace write token: set HF_TOKEN on the server or paste your hf_... \
             write token",
        )
        .into_response();
    };
    let endpoint = std::env::var("HF_ENDPOINT")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| DEFAULT_HF_ENDPOINT.to_owned());

    let opts = PushHubOptions {
        source_path,
        repo_id: req.repo_id.trim().to_owned(),
        is_dataset: req.is_dataset,
        private: req.private,
        commit_message: req
            .commit_message
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "Upload trained model via Tensa Studio".to_owned()),
        endpoint,
        token: SecretString::from(tok.trim().to_owned()),
    };

    match push_to_hf_hub(&opts).await {
        Ok(report) => Json(report).into_response(),
        Err(e) => {
            TrainApiError::bad_request(format!("HuggingFace push failed: {e}")).into_response()
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct MergeAdapterRequest {
    model: String,
    adapter_dir: String,
    out_dir: String,
}

/// `POST /v1/train/merge` — offline zero-GPU-VRAM merge of a trained PEFT LoRA adapter into a
/// standalone Hugging Face safetensors model directory.
pub(super) async fn merge_train_adapter(
    State(state): State<TensaServerState>,
    Json(req): Json<MergeAdapterRequest>,
) -> Response {
    let model_dir = match resolve_model_path_async(
        &req.model,
        &crate::train_manager(&state).config.allowed_model_roots,
    )
    .await
    {
        Ok(p) => p,
        Err(e) => return e.into_response(),
    };
    let adapter_dir = match resolve_output_dir(
        &req.adapter_dir,
        "adapterDir",
        crate::train_manager(&state)
            .config
            .allowed_output_root
            .as_deref(),
        true,
    ) {
        Ok(p) => p,
        Err(e) => return e.into_response(),
    };
    let out_dir = match resolve_output_dir(
        &req.out_dir,
        "outDir",
        crate::train_manager(&state)
            .config
            .allowed_output_root
            .as_deref(),
        false,
    ) {
        Ok(p) => p,
        Err(e) => return e.into_response(),
    };
    let out_display = out_dir.display().to_string();

    let res = tokio::task::spawn_blocking(move || {
        merge_peft_to_safetensors(&model_dir, &adapter_dir, &out_dir)
    })
    .await;

    match res {
        Ok(Ok(report)) => Json(serde_json::json!({
            "outDir": out_display,
            "shardsWritten": report.shards_written,
            "fusedProjections": report.fused_projections,
            "totalTensors": report.total_tensors,
            "totalBytes": report.total_bytes,
            "rank": report.rank,
            "scale": report.scale,
        }))
        .into_response(),
        Ok(Err(e)) => TrainApiError::bad_request(format!("merge failed: {e}")).into_response(),
        Err(e) => TrainApiError::internal(format!("merge worker panicked: {e}")).into_response(),
    }
}

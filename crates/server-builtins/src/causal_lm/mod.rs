//! Dense Causal LM inference, hot-swappable PEFT LoRA / Context Cartridge serving, and
//! truncated-depth Model Router HTTP/SSE endpoints (`/v1/lm/*` and `/v1/route`).
#![forbid(unsafe_code)]

mod batch;
mod handlers;

use std::{
    collections::{BTreeMap, VecDeque},
    fmt,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::Instant,
};

use serde::{Deserialize, Serialize};
use tensa_core::{Backend as _, DeviceKind};
use tensa_lm_train::{
    AdapterInfo, BaseQuantMode, CartridgeInfo, CausalLmInferenceEngine, CausalLmModel, ChatMessage,
    ContinuousBatchConfig, ContinuousBatchEngine, KvCacheDType, ModelRouter, RouterPrediction,
    SamplingParams, extract_truncated_hidden, validate_registry_name,
};
use tokio::sync::{mpsc, oneshot, watch};

use self::batch::run_serve_continuous_batch;
pub use self::handlers::build_causal_lm_v1_router;
pub(crate) use self::handlers::{chat_for_mounted_adapter, chat_for_service};
use crate::chat_runtime::ChatFinishReason;

const ACTOR_QUEUE_CAP: usize = 128;

pub(super) type PromptEncoderFn = dyn Fn(&[ChatMessage]) -> Result<Vec<u32>, String> + Send + Sync;
pub(super) type TokenDecoderFn = dyn Fn(&[u32]) -> Result<String, String> + Send + Sync;

/// Startup configuration for [`CausalLmService`].
#[derive(Debug, Clone)]
pub struct CausalLmServiceConfig {
    /// Model ID advertised by `/v1/lm/models` and matched against `model` in chat requests.
    pub model_id: String,
    /// Local HuggingFace checkpoint directory (`qwen2`, `qwen3`, `llama`, or `mistral`).
    pub model_dir: PathBuf,
    /// Base quantization mode (`Bf16`, `Q8`, or `Q4`).
    pub quant: BaseQuantMode,
    /// Initial PEFT LoRA adapters `(name, dir)` to pre-register on startup.
    pub adapters: Vec<(String, PathBuf)>,
    /// Initial Context Cartridges `(name, dir)` to pre-register on startup.
    pub cartridges: Vec<(String, PathBuf)>,
    /// Initial trained Model Routers `(name, dir)` to pre-register on startup.
    pub routers: Vec<(String, PathBuf)>,
    /// Optional root directory restricting runtime `POST /v1/lm/adapters` and
    /// `POST /v1/lm/cartridges` paths.
    pub allowed_artifact_root: Option<PathBuf>,
}

/// Metadata snapshot of a registered Model Router.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RouterInfo {
    /// Registered router name.
    pub name: String,
    /// Number of truncated transformer layers executed per routing query.
    pub truncate_layers: usize,
    /// Candidate backend models and normalized costs.
    pub candidates: Vec<String>,
    /// Post-hoc calibration temperature.
    pub temperature: f32,
}

/// Summary returned by `GET /v1/lm/models`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CausalLmStatus {
    /// Model ID.
    pub model_id: String,
    /// HuggingFace `model_type` (`qwen2`, `qwen3`, `llama`, `mistral`).
    pub model_type: String,
    /// Active quantization label.
    pub quant: String,
    /// Loaded PEFT LoRA adapters.
    pub adapters: Vec<AdapterInfo>,
    /// Loaded Context Cartridges.
    pub cartridges: Vec<CartridgeInfo>,
    /// Loaded Model Routers.
    pub routers: Vec<RouterInfo>,
}

/// Response returned by `POST /v1/route`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RouteResponse {
    /// Name of the router that produced this decision.
    pub router: String,
    /// Routing prediction (`selectedModel`, `probabilities`, `utilities`).
    #[serde(flatten)]
    pub prediction: RouterPrediction,
    /// Truncated-depth hidden extraction + head inference latency in milliseconds.
    pub latency_ms: f64,
}

#[derive(Debug, Clone, Copy)]
pub(super) enum ArtifactKind {
    Adapter,
    Cartridge,
}

impl ArtifactKind {
    /// Returns `(label, load_error_code, not_found_error_code)`.
    pub(super) const fn meta(self) -> (&'static str, &'static str, &'static str) {
        match self {
            Self::Adapter => ("adapter", "adapter_load_failed", "adapter_not_found"),
            Self::Cartridge => ("cartridge", "cartridge_load_failed", "cartridge_not_found"),
        }
    }
}

/// Raw token-ID stream event emitted by the GPU actor thread so all UTF-8 incremental decoding
/// runs off the GPU critical path in parallel on Tokio worker threads.
pub(super) enum RawStreamEvent {
    Token(u32),
    Done {
        prompt_tokens: usize,
        completion_tokens: usize,
        finish_reason: ChatFinishReason,
    },
}

/// Raw completion token IDs returned for non-streaming requests so final detokenization runs off
/// the GPU worker thread.
pub(super) struct RawCompletionOutput {
    pub completion_ids: Vec<u32>,
    pub prompt_tokens: usize,
    pub finish_reason: ChatFinishReason,
}

pub(super) struct GenerateRequest {
    pub prompt_ids: Vec<u32>,
    pub params: SamplingParams,
    pub adapter: Option<String>,
    pub cartridge: Option<String>,
    pub seed: u64,
    pub ready_tx: Option<oneshot::Sender<Result<(), String>>>,
    pub stream_tx: Option<mpsc::UnboundedSender<RawStreamEvent>>,
    pub reply: Option<oneshot::Sender<Result<RawCompletionOutput, String>>>,
}

pub(super) enum ActorCmd {
    Status {
        reply: oneshot::Sender<CausalLmStatus>,
    },
    RegisterArtifact {
        kind: ArtifactKind,
        name: String,
        dir: PathBuf,
        reply: oneshot::Sender<Result<serde_json::Value, String>>,
    },
    RemoveArtifact {
        kind: ArtifactKind,
        name: String,
        reply: oneshot::Sender<bool>,
    },
    Generate(GenerateRequest),
    Route {
        router_name: Option<String>,
        prompt: String,
        lambda: f32,
        reply: oneshot::Sender<Result<RouteResponse, String>>,
    },
    Shutdown,
}

pub(super) fn emit_raw_stream_token(
    tx: Option<&mpsc::UnboundedSender<RawStreamEvent>>,
    tok_id: u32,
) -> bool {
    match tx {
        Some(tx) => tx.send(RawStreamEvent::Token(tok_id)).is_ok(),
        None => true,
    }
}

pub(super) fn finalize_raw_generation(
    completion_ids: Vec<u32>,
    prompt_tokens: usize,
    finish_reason: ChatFinishReason,
    stream_tx: Option<&mpsc::UnboundedSender<RawStreamEvent>>,
    reply: Option<oneshot::Sender<Result<RawCompletionOutput, String>>>,
) {
    if let Some(tx) = stream_tx {
        let _ = tx.send(RawStreamEvent::Done {
            prompt_tokens,
            completion_tokens: completion_ids.len(),
            finish_reason,
        });
    }
    if let Some(reply_tx) = reply {
        let _ = reply_tx.send(Ok(RawCompletionOutput {
            completion_ids,
            prompt_tokens,
            finish_reason,
        }));
    }
}

pub(super) fn validate_or_reject(
    engine: &CausalLmInferenceEngine<tensa::DefaultBackend>,
    mut req: GenerateRequest,
) -> Option<GenerateRequest> {
    if req.params.stop_token_ids.is_empty() {
        req.params
            .stop_token_ids
            .extend_from_slice(&engine.model().config().eos_token_ids);
    }
    let res = (|| {
        if req.prompt_ids.is_empty() {
            return Err("prompt tokenized to 0 tokens".to_owned());
        }
        if let Some(ref a) = req.adapter
            && !engine.list_adapters().iter().any(|info| &info.name == a)
        {
            return Err(format!("unknown PEFT adapter `{a}`"));
        }
        if let Some(ref c) = req.cartridge
            && !engine.list_cartridges().iter().any(|info| &info.name == c)
        {
            return Err(format!("unknown cartridge `{c}`"));
        }
        Ok(())
    })();
    match res {
        Ok(()) => Some(req),
        Err(err) => {
            if let Some(rtx) = req.ready_tx.take() {
                let _ = rtx.send(Err(err.clone()));
            }
            if let Some(reply_tx) = req.reply.take() {
                let _ = reply_tx.send(Err(err));
            }
            None
        }
    }
}

fn handle_route(
    engine: &CausalLmInferenceEngine<tensa::DefaultBackend>,
    routers: &BTreeMap<String, ModelRouter>,
    router_name: Option<String>,
    prompt: &str,
    lambda: f32,
) -> Result<RouteResponse, String> {
    let (name, router) = match router_name {
        Some(n) => (
            n.clone(),
            routers
                .get(&n)
                .ok_or_else(|| format!("unknown router `{n}`"))?,
        ),
        None => routers
            .iter()
            .next()
            .map(|(k, v)| (k.clone(), v))
            .ok_or_else(|| "no ModelRouter registered".to_owned())?,
    };
    let t0 = Instant::now();
    let enc = engine
        .model()
        .tokenizer()
        .encode(prompt, true)
        .map_err(|e| e.to_string())?;
    let ids = enc.get_ids();
    if ids.is_empty() {
        return Err("prompt tokenized to 0 tokens".to_owned());
    }
    let feats = extract_truncated_hidden(engine.model(), &[ids], router.truncate_layers)
        .map_err(|e| e.to_string())?;
    let feat = feats
        .first()
        .ok_or_else(|| "router hidden extractor returned empty output".to_owned())?;
    Ok(RouteResponse {
        router: name,
        prediction: router.route(feat, lambda).map_err(|e| e.to_string())?,
        latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

pub(super) fn parse_serve_kv_dtype(raw: Option<&str>, is_sm80_cuda: bool) -> KvCacheDType {
    match raw.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        Some("fp8" | "fp8_e4m3" | "e4m3") => KvCacheDType::Fp8E4M3,
        Some("bf16") => KvCacheDType::Bf16,
        _ => {
            if is_sm80_cuda {
                KvCacheDType::Fp8E4M3
            } else {
                KvCacheDType::Bf16
            }
        }
    }
}

fn resolve_serve_kv_dtype(dev: &tensa::DefaultBackend) -> KvCacheDType {
    let caps = dev.caps();
    let is_sm80_cuda = caps.kind == DeviceKind::Cuda && caps.has_matrix_units;
    let raw = std::env::var("TENSA_SERVE_KV_DTYPE").ok();
    parse_serve_kv_dtype(raw.as_deref(), is_sm80_cuda)
}

fn resolve_serve_max_num_seqs(dev: &tensa::DefaultBackend) -> usize {
    if let Ok(raw) = std::env::var("TENSA_SERVE_MAX_NUM_SEQS")
        && let Ok(parsed) = raw.trim().parse::<usize>()
        && parsed > 0
    {
        return parsed.clamp(1, 1024);
    }
    let ws_gib = dev.recommended_max_working_set_bytes() / (1024 * 1024 * 1024);
    if ws_gib >= 16 { 64 } else { 32 }
}

fn resolve_serve_async_overlap() -> bool {
    std::env::var("TENSA_SERVE_ASYNC_OVERLAP")
        .map_or(true, |v| v != "0" && !v.eq_ignore_ascii_case("false"))
}

pub(super) fn resolve_serve_max_model_len_for_device(
    kind: DeviceKind,
    ws_gib: u64,
    model_max_pos: usize,
    env_override: Option<&str>,
) -> usize {
    let model_cap = model_max_pos.max(32);
    if let Some(raw) = env_override
        && let Ok(parsed) = raw.trim().parse::<usize>()
        && parsed >= 32
    {
        return parsed.min(model_cap);
    }
    let default_cap = if kind == DeviceKind::Cpu {
        4096
    } else if ws_gib >= 24 {
        32_768
    } else if ws_gib >= 12 {
        16_384
    } else {
        8192
    };
    model_cap.min(default_cap)
}

fn resolve_serve_max_model_len(dev: &tensa::DefaultBackend, model_max_pos: usize) -> usize {
    let ws_gib = dev.recommended_max_working_set_bytes() / (1024 * 1024 * 1024);
    let raw = std::env::var("TENSA_SERVE_MAX_MODEL_LEN").ok();
    resolve_serve_max_model_len_for_device(dev.caps().kind, ws_gib, model_max_pos, raw.as_deref())
}

pub(super) fn resolve_serve_gpu_mem_util_for_device(
    kind: DeviceKind,
    env_override: Option<&str>,
) -> f32 {
    if let Some(raw) = env_override
        && let Ok(parsed) = raw.trim().parse::<f32>()
        && parsed.is_finite()
        && (0.10..=0.95).contains(&parsed)
    {
        return parsed;
    }
    if kind == DeviceKind::Cuda { 0.75 } else { 0.50 }
}

fn resolve_serve_gpu_mem_util(dev: &tensa::DefaultBackend) -> f32 {
    let raw = std::env::var("TENSA_SERVE_GPU_MEM_UTIL").ok();
    resolve_serve_gpu_mem_util_for_device(dev.caps().kind, raw.as_deref())
}

fn ensure_batch_engine<'a>(
    slot: &'a mut Option<ContinuousBatchEngine<tensa::DefaultBackend>>,
    engine: &CausalLmInferenceEngine<tensa::DefaultBackend>,
) -> Option<&'a mut ContinuousBatchEngine<tensa::DefaultBackend>> {
    if slot.is_none() {
        let dev = engine.model().dev.as_ref();
        let max_num_seqs = resolve_serve_max_num_seqs(dev);
        let kv_dtype = resolve_serve_kv_dtype(dev);
        let enable_async_overlap = resolve_serve_async_overlap();
        let max_model_len =
            resolve_serve_max_model_len(dev, engine.model().config().max_position_embeddings);
        let gpu_memory_utilization = resolve_serve_gpu_mem_util(dev);
        let cfg = ContinuousBatchConfig {
            max_num_seqs,
            max_num_batched_tokens: 4096,
            max_model_len,
            gpu_memory_utilization,
            kv_dtype,
            enable_prefix_cache: true,
            enable_async_overlap,
            ..ContinuousBatchConfig::default()
        };
        match ContinuousBatchEngine::new(Arc::clone(engine.model()), cfg) {
            Ok(cb) => {
                tracing::info!(
                    max_num_seqs = cb.config().max_num_seqs,
                    max_num_batched_tokens = cb.config().max_num_batched_tokens,
                    max_model_len = cb.config().max_model_len,
                    gpu_memory_utilization = cb.config().gpu_memory_utilization,
                    kv_dtype = ?cb.config().kv_dtype,
                    async_overlap = cb.config().enable_async_overlap,
                    kv_blocks = cb.stats().kv.total_blocks,
                    "initialized CausalLmService ContinuousBatchEngine"
                );
                *slot = Some(cb);
            }
            Err(err) => tracing::warn!(
                error = %err,
                "ContinuousBatchEngine init failed; falling back to single-stream engine"
            ),
        }
    }
    slot.as_mut()
}

/// Cloneable handle to the dedicated single-thread Causal LM inference & routing actor.
#[derive(Clone)]
pub struct CausalLmService {
    model_id: String,
    allowed_artifact_root: Option<PathBuf>,
    tx: mpsc::Sender<ActorCmd>,
    stopped: Arc<AtomicBool>,
    done: watch::Receiver<bool>,
    prompt_encoder: Arc<PromptEncoderFn>,
    token_decoder: Arc<TokenDecoderFn>,
    eos_token_ids: Arc<[u32]>,
}

impl fmt::Debug for CausalLmService {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CausalLmService")
            .field("model_id", &self.model_id)
            .field("allowed_artifact_root", &self.allowed_artifact_root)
            .field("stopped", &self.stopped.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

impl CausalLmService {
    /// Loads the Causal LM checkpoint onto the active GPU backend and spawns a dedicated worker
    /// thread owning the GPU inference engine and registered routers.
    ///
    /// # Errors
    ///
    /// Returns an error string if model/adapter/cartridge/router loading or thread spawn fails.
    pub fn spawn(
        backend: Arc<tensa::DefaultBackend>,
        cfg: CausalLmServiceConfig,
    ) -> Result<Self, String> {
        let model = Arc::new(
            CausalLmModel::load_with_quant(backend, &cfg.model_dir, cfg.quant)
                .map_err(|e| format!("failed to load Causal LM `{}`: {e}", cfg.model_id))?,
        );
        let mut engine = CausalLmInferenceEngine::new(model, 512)
            .map_err(|e| format!("failed to allocate Causal LM inference engine: {e}"))?;

        for (name, dir) in &cfg.adapters {
            engine
                .register_adapter(name, dir)
                .map_err(|e| format!("failed to load adapter `{name}`: {e}"))?;
        }
        for (name, dir) in &cfg.cartridges {
            engine
                .register_cartridge(name, dir)
                .map_err(|e| format!("failed to load cartridge `{name}`: {e}"))?;
        }
        let mut routers = BTreeMap::new();
        for (name, dir) in &cfg.routers {
            validate_registry_name(name)
                .map_err(|e| format!("invalid router name `{name}`: {e}"))?;
            let router = ModelRouter::load(dir)
                .map_err(|e| format!("failed to load router `{name}`: {e}"))?;
            routers.insert(name.clone(), router);
        }

        let quant_label = match cfg.quant {
            BaseQuantMode::Bf16 => "bf16".to_owned(),
            BaseQuantMode::Q8 { group_size } => format!("q8(g={group_size})"),
            BaseQuantMode::Q4 { group_size } => format!("q4(g={group_size})"),
            BaseQuantMode::DynamicQ4 { group_size } => format!("dynamic_q4(g={group_size})"),
        };

        Self::spawn_from_engine(
            cfg.model_id,
            quant_label,
            cfg.allowed_artifact_root,
            engine,
            routers,
        )
    }

    /// Spawns a service from a pre-built [`CausalLmInferenceEngine`] and router map (useful for
    /// tests and programmatic embedding).
    ///
    /// # Errors
    ///
    /// Returns an error string if spawning the dedicated worker thread fails.
    pub fn spawn_from_engine(
        model_id: String,
        quant_label: String,
        allowed_artifact_root: Option<PathBuf>,
        mut engine: CausalLmInferenceEngine<tensa::DefaultBackend>,
        routers: BTreeMap<String, ModelRouter>,
    ) -> Result<Self, String> {
        let (tx, mut rx) = mpsc::channel::<ActorCmd>(ACTOR_QUEUE_CAP);
        let stopped = Arc::new(AtomicBool::new(false));
        let stopped_worker = Arc::clone(&stopped);
        let (done_tx, done) = watch::channel(false);
        let mid = model_id.clone();

        // Clone only CPU-side tokenizer/template handles (zero GPU buffer references!) so HTTP
        // handlers tokenize prompts and decode output tokens in parallel on Tokio workers without
        // retaining model weights across `shutdown()`.
        let tok_for_encode = engine.model().tokenizer().clone();
        let tmpl_for_encode = engine.model().chat_template().clone();
        let prompt_encoder: Arc<PromptEncoderFn> = Arc::new(move |messages: &[ChatMessage]| {
            tmpl_for_encode
                .encode_generation_prompt(&tok_for_encode, messages)
                .map_err(|e| e.to_string())
        });
        let tok_for_decode = engine.model().tokenizer().clone();
        let token_decoder: Arc<TokenDecoderFn> = Arc::new(move |ids: &[u32]| {
            tok_for_decode.decode(ids, true).map_err(|e| e.to_string())
        });
        let eos_token_ids: Arc<[u32]> = Arc::from(engine.model().config().eos_token_ids.as_slice());

        struct DoneOnDrop(watch::Sender<bool>);
        impl Drop for DoneOnDrop {
            fn drop(&mut self) {
                self.0.send_replace(true);
            }
        }

        thread::Builder::new()
            .name(format!("tensa-lm-infer-{mid}"))
            .spawn(move || {
                let _done = DoneOnDrop(done_tx);
                let mut batch_engine: Option<ContinuousBatchEngine<tensa::DefaultBackend>> = None;
                let mut deferred_cmds: VecDeque<ActorCmd> = VecDeque::new();
                while !stopped_worker.load(Ordering::Acquire) {
                    let Some(cmd) = deferred_cmds.pop_front().or_else(|| rx.blocking_recv()) else {
                        break;
                    };
                    if stopped_worker.load(Ordering::Acquire) {
                        break;
                    }
                    match cmd {
                        ActorCmd::Status { reply } => {
                            let _ = reply.send(CausalLmStatus {
                                model_id: mid.clone(),
                                model_type: engine.model().config().model_type.clone(),
                                quant: quant_label.clone(),
                                adapters: engine.list_adapters(),
                                cartridges: engine.list_cartridges(),
                                routers: routers
                                    .iter()
                                    .map(|(name, r)| RouterInfo {
                                        name: name.clone(),
                                        truncate_layers: r.truncate_layers,
                                        candidates: r
                                            .models
                                            .iter()
                                            .map(|m| m.name.clone())
                                            .collect(),
                                        temperature: r.temperature,
                                    })
                                    .collect(),
                            });
                        }
                        ActorCmd::RegisterArtifact {
                            kind,
                            name,
                            dir,
                            reply,
                        } => {
                            let res = match kind {
                                ArtifactKind::Adapter => engine
                                    .register_adapter(&name, &dir)
                                    .map(|i| serde_json::json!(i)),
                                ArtifactKind::Cartridge => engine
                                    .register_cartridge(&name, &dir)
                                    .map(|i| serde_json::json!(i)),
                            };
                            let _ = reply.send(res.map_err(|e| e.to_string()));
                        }
                        ActorCmd::RemoveArtifact { kind, name, reply } => {
                            let removed = match kind {
                                ArtifactKind::Adapter => engine.remove_adapter(&name),
                                ArtifactKind::Cartridge => engine.remove_cartridge(&name),
                            };
                            let _ = reply.send(removed);
                        }
                        ActorCmd::Generate(req) => {
                            let Some(mut req) = validate_or_reject(&engine, req) else {
                                continue;
                            };
                            if let Some(rtx) = req.ready_tx.take() {
                                let _ = rtx.send(Ok(()));
                            }
                            if req.adapter.is_none()
                                && req.cartridge.is_none()
                                && let Some(cb) = ensure_batch_engine(&mut batch_engine, &engine)
                                && req.prompt_ids.len() < cb.config().max_model_len
                            {
                                run_serve_continuous_batch(
                                    cb,
                                    &engine,
                                    &mut rx,
                                    &mut deferred_cmds,
                                    &stopped_worker,
                                    req,
                                );
                                continue;
                            }
                            let prompt_tokens = req.prompt_ids.len();
                            let stream_tx = req.stream_tx.take();
                            let reply = req.reply.take();
                            match engine.generate_stream(
                                &req.prompt_ids,
                                &req.params,
                                req.adapter.as_deref(),
                                req.cartridge.as_deref(),
                                req.seed,
                                |tid, _delta| {
                                    !stopped_worker.load(Ordering::Acquire)
                                        && emit_raw_stream_token(stream_tx.as_ref(), tid)
                                },
                            ) {
                                Ok(rollout) => {
                                    let reason = if rollout.finished_eos {
                                        ChatFinishReason::Stop
                                    } else {
                                        ChatFinishReason::Length
                                    };
                                    finalize_raw_generation(
                                        rollout.completion_ids,
                                        prompt_tokens,
                                        reason,
                                        stream_tx.as_ref(),
                                        reply,
                                    );
                                }
                                Err(err) => {
                                    if let Some(reply_tx) = reply {
                                        let _ = reply_tx.send(Err(err.to_string()));
                                    }
                                }
                            }
                        }
                        ActorCmd::Route {
                            router_name,
                            prompt,
                            lambda,
                            reply,
                        } => {
                            let _ = reply.send(handle_route(
                                &engine,
                                &routers,
                                router_name,
                                &prompt,
                                lambda,
                            ));
                        }
                        ActorCmd::Shutdown => break,
                    }
                }
            })
            .map_err(|e| format!("failed to spawn Causal LM inference thread: {e}"))?;

        Ok(Self {
            model_id,
            allowed_artifact_root,
            tx,
            stopped,
            done,
            prompt_encoder,
            token_decoder,
            eos_token_ids,
        })
    }

    pub(super) fn encode_prompt(&self, messages: &[ChatMessage]) -> Result<Vec<u32>, String> {
        (self.prompt_encoder)(messages)
    }

    pub(super) fn decode_tokens(&self, ids: &[u32]) -> Result<String, String> {
        (self.token_decoder)(ids)
    }

    pub(super) fn token_decoder(&self) -> Arc<TokenDecoderFn> {
        Arc::clone(&self.token_decoder)
    }

    pub(super) fn eos_token_ids(&self) -> &[u32] {
        &self.eos_token_ids
    }

    pub(super) async fn ask<T>(
        &self,
        build: impl FnOnce(oneshot::Sender<T>) -> ActorCmd,
    ) -> Result<T, &'static str> {
        let (tx, rx) = oneshot::channel();
        self.tx
            .send(build(tx))
            .await
            .map_err(|_| "Causal LM worker exited")?;
        rx.await.map_err(|_| "Causal LM worker dropped reply")
    }

    /// Signals the dedicated worker thread to stop, interrupts any in-flight generation at the
    /// next token boundary, and awaits full worker exit and GPU weight deallocation — even if
    /// cloned router handles remain alive.
    pub async fn shutdown(&self) {
        self.stopped.store(true, Ordering::Release);
        let mut done = self.done.clone();
        if *done.borrow() {
            return;
        }
        if self.tx.try_send(ActorCmd::Shutdown).is_err() {
            let _ = self.tx.send(ActorCmd::Shutdown).await;
        }
        tensa_server::wait_shutdown_rx(&mut done).await;
    }

    /// Returns `true` once the dedicated worker thread has exited and released its model.
    #[must_use]
    pub fn is_stopped(&self) -> bool {
        *self.done.borrow()
    }

    /// Configured model ID.
    #[must_use]
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    /// Returns `true` if `requested` targets this Causal LM model (either exact `model_id` or
    /// `model_id:adapter`).
    #[must_use]
    pub fn matches_model(&self, requested: &str) -> bool {
        requested == self.model_id
            || requested
                .strip_prefix(&self.model_id)
                .is_some_and(|rest| rest.starts_with(':'))
    }

    /// Hot-registers a PEFT LoRA adapter directory on this running service.
    pub(crate) async fn register_adapter_dir(
        &self,
        name: String,
        dir: PathBuf,
    ) -> Result<serde_json::Value, String> {
        self.ask(|reply| ActorCmd::RegisterArtifact {
            kind: ArtifactKind::Adapter,
            name,
            dir,
            reply,
        })
        .await
        .map_err(str::to_owned)?
    }

    /// Runs one non-streaming chat turn on this running service, optionally applying a registered
    /// LoRA adapter.
    pub(crate) async fn generate_chat_text(
        &self,
        messages: Vec<ChatMessage>,
        adapter: Option<String>,
        max_new_tokens: usize,
        temperature: f32,
        seed: u64,
    ) -> Result<String, String> {
        let prompt_ids = self.encode_prompt(&messages)?;
        let out = self
            .ask(|reply| {
                ActorCmd::Generate(GenerateRequest {
                    prompt_ids,
                    adapter,
                    cartridge: None,
                    params: SamplingParams {
                        max_new_tokens: max_new_tokens.clamp(1, 1024),
                        temperature: temperature.clamp(0.0, 2.0),
                        top_k: 0,
                        top_p: 0.95,
                        stop_token_ids: self.eos_token_ids.to_vec(),
                    },
                    seed,
                    ready_tx: None,
                    stream_tx: None,
                    reply: Some(reply),
                })
            })
            .await
            .map_err(str::to_owned)??;
        self.decode_tokens(&out.completion_ids)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_parse_serve_kv_dtype_override_and_sm80_default() {
        assert_eq!(parse_serve_kv_dtype(None, true), KvCacheDType::Fp8E4M3);
        assert_eq!(parse_serve_kv_dtype(None, false), KvCacheDType::Bf16);
        assert_eq!(
            parse_serve_kv_dtype(Some("auto"), true),
            KvCacheDType::Fp8E4M3
        );
        assert_eq!(
            parse_serve_kv_dtype(Some("auto"), false),
            KvCacheDType::Bf16
        );
        assert_eq!(
            parse_serve_kv_dtype(Some("fp8"), false),
            KvCacheDType::Fp8E4M3
        );
        assert_eq!(
            parse_serve_kv_dtype(Some("FP8_E4M3"), false),
            KvCacheDType::Fp8E4M3
        );
        assert_eq!(
            parse_serve_kv_dtype(Some("e4m3"), false),
            KvCacheDType::Fp8E4M3
        );
        assert_eq!(parse_serve_kv_dtype(Some("bf16"), true), KvCacheDType::Bf16);
        assert_eq!(parse_serve_kv_dtype(Some("BF16"), true), KvCacheDType::Bf16);
    }

    #[test]
    fn test_should_support_long_context_and_cuda_mem_util_in_serve_batch_config() {
        // 40 GiB A100 with Qwen3-1.7B (40960 max_pos) must support >= 6.7K contexts in
        // ContinuousBatchEngine (32K default) instead of falling back to single-stream!
        assert_eq!(
            resolve_serve_max_model_len_for_device(DeviceKind::Cuda, 39, 40_960, None),
            32_768
        );
        assert_eq!(
            resolve_serve_max_model_len_for_device(DeviceKind::Cuda, 16, 40_960, None),
            16_384
        );
        assert_eq!(
            resolve_serve_max_model_len_for_device(DeviceKind::Metal, 64, 40_960, None),
            32_768
        );
        // Synthetic tiny models stay clamped to model_max_pos.
        assert_eq!(
            resolve_serve_max_model_len_for_device(DeviceKind::Cuda, 39, 256, None),
            256
        );
        // Explicit env override is honored and clamped to model_max_pos.
        assert_eq!(
            resolve_serve_max_model_len_for_device(DeviceKind::Cuda, 39, 40_960, Some("12288")),
            12_288
        );
        assert!(
            (resolve_serve_gpu_mem_util_for_device(DeviceKind::Cuda, None) - 0.75).abs() < 1e-6
        );
        assert!(
            (resolve_serve_gpu_mem_util_for_device(DeviceKind::Metal, None) - 0.50).abs() < 1e-6
        );
        assert!(
            (resolve_serve_gpu_mem_util_for_device(DeviceKind::Cuda, Some("0.85")) - 0.85).abs()
                < 1e-6
        );
    }
}

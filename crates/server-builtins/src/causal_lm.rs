//! Dense Causal LM inference, hot-swappable PEFT LoRA / Context Cartridge serving, and
//! truncated-depth Model Router HTTP/SSE endpoints (`/v1/lm/*` and `/v1/route`).
//!
//! Closes the train-to-serve loop for `tensa-lm-train` artifacts:
//! - `POST /v1/lm/chat/completions` (and `/v1/chat/completions` when no Qwen4 chat state is
//!   attached) — OpenAI-compatible chat completions with optional `adapter` (or `model: "id:name"`)
//!   and `cartridge` soft-prefix injection, supporting both JSON and `stream: true` SSE.
//! - `GET / POST /v1/lm/adapters`, `DELETE /v1/lm/adapters/{name}` — hot-register/remove PEFT LoRA
//!   adapters at runtime on BF16/Q8/Q4 bases.
//! - `GET / POST /v1/lm/cartridges`, `DELETE /v1/lm/cartridges/{name}` — hot-register/remove
//!   Context Cartridge soft-prefix embeddings at runtime.
//! - `GET /v1/lm/models` — inspect the active Causal LM backbone, adapters, cartridges, and
//!   routers.
//! - `POST /v1/route` — run a trained truncated-depth [`tensa_lm_train::ModelRouter`] to pick the
//!   Pareto-optimal candidate model for a prompt.
#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, HashMap, VecDeque},
    convert::Infallible,
    path::{Component, Path as FsPath, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use axum::{
    Json, Router,
    extract::{Path, State},
    http::StatusCode,
    response::{
        IntoResponse, Response,
        sse::{Event, KeepAlive, Sse},
    },
    routing::{delete, get, post},
};
use futures_util::stream;
use serde::{Deserialize, Serialize};
use tensa_lm_train::{
    AdapterInfo, BaseQuantMode, BatchRequest, CartridgeInfo, CausalLmInferenceEngine,
    CausalLmModel, ChatMessage, ContinuousBatchConfig, ContinuousBatchEngine, FinishReason,
    ModelRouter, RouterPrediction, SamplingParams, extract_truncated_hidden,
    validate_registry_name,
};
use tensa_server::{TensaServerState, routes::api_error};
use tokio::sync::{mpsc, oneshot, watch};
use uuid::Uuid;

const ACTOR_QUEUE_CAP: usize = 32;
const MAX_MESSAGES: usize = 128;
const MAX_PROMPT_BYTES: usize = 256 * 1024;
const MAX_NEW_TOKENS_CAP: usize = 4096;
const MAX_PATH_BYTES: usize = 512;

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

#[derive(Debug)]
struct StreamTokenEvent {
    delta: String,
    finished: bool,
    finish_reason: Option<String>,
    prompt_tokens: usize,
    completion_tokens: usize,
}

enum ActorCmd {
    Status {
        reply: oneshot::Sender<CausalLmStatus>,
    },
    RegisterAdapter {
        name: String,
        dir: PathBuf,
        reply: oneshot::Sender<Result<AdapterInfo, String>>,
    },
    RemoveAdapter {
        name: String,
        reply: oneshot::Sender<bool>,
    },
    RegisterCartridge {
        name: String,
        dir: PathBuf,
        reply: oneshot::Sender<Result<CartridgeInfo, String>>,
    },
    RemoveCartridge {
        name: String,
        reply: oneshot::Sender<bool>,
    },
    Generate {
        messages: Vec<ChatMessage>,
        params: SamplingParams,
        adapter: Option<String>,
        cartridge: Option<String>,
        seed: u64,
        ready_tx: Option<oneshot::Sender<Result<(), String>>>,
        stream_tx: Option<mpsc::UnboundedSender<StreamTokenEvent>>,
        reply: oneshot::Sender<Result<GenerateResult, String>>,
    },
    Route {
        router_name: Option<String>,
        prompt: String,
        lambda: f32,
        reply: oneshot::Sender<Result<RouteResponse, String>>,
    },
    Shutdown,
}

#[derive(Debug)]
struct GenerateResult {
    text: String,
    prompt_tokens: usize,
    completion_tokens: usize,
    finish_reason: String,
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

/// Cloneable handle to the dedicated single-thread Causal LM inference & routing actor.
#[derive(Debug, Clone)]
pub struct CausalLmService {
    model_id: String,
    allowed_artifact_root: Option<PathBuf>,
    tx: mpsc::Sender<ActorCmd>,
    stopped: Arc<AtomicBool>,
    done: watch::Receiver<bool>,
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
        let mid_for_thread = model_id.clone();

        struct DoneOnDrop(watch::Sender<bool>);
        impl Drop for DoneOnDrop {
            fn drop(&mut self) {
                self.0.send_replace(true);
            }
        }

        thread::Builder::new()
            .name(format!("tensa-lm-infer-{mid_for_thread}"))
            .spawn(move || {
                let _done = DoneOnDrop(done_tx);
                let mut batch_engine: Option<ContinuousBatchEngine<tensa::DefaultBackend>> = None;
                let mut deferred_cmds: VecDeque<ActorCmd> = VecDeque::new();
                loop {
                    if stopped_worker.load(Ordering::Acquire) {
                        break;
                    }
                    let cmd = match deferred_cmds.pop_front() {
                        Some(c) => c,
                        None => match rx.blocking_recv() {
                            Some(c) => c,
                            None => break,
                        },
                    };
                    if stopped_worker.load(Ordering::Acquire) {
                        break;
                    }
                    match cmd {
                        ActorCmd::Status { reply } => {
                            let status = CausalLmStatus {
                                model_id: mid_for_thread.clone(),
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
                            };
                            let _ = reply.send(status);
                        }
                        ActorCmd::RegisterAdapter { name, dir, reply } => {
                            let res = engine
                                .register_adapter(&name, &dir)
                                .map_err(|e| e.to_string());
                            let _ = reply.send(res);
                        }
                        ActorCmd::RemoveAdapter { name, reply } => {
                            let _ = reply.send(engine.remove_adapter(&name));
                        }
                        ActorCmd::RegisterCartridge { name, dir, reply } => {
                            let res = engine
                                .register_cartridge(&name, &dir)
                                .map_err(|e| e.to_string());
                            let _ = reply.send(res);
                        }
                        ActorCmd::RemoveCartridge { name, reply } => {
                            let _ = reply.send(engine.remove_cartridge(&name));
                        }
                        ActorCmd::Generate {
                            messages,
                            mut params,
                            adapter,
                            cartridge,
                            seed,
                            ready_tx,
                            stream_tx,
                            reply,
                        } => {
                            if params.stop_token_ids.is_empty() {
                                params
                                    .stop_token_ids
                                    .extend_from_slice(&engine.model().config().eos_token_ids);
                            }
                            let precheck = (|| -> Result<Vec<u32>, String> {
                                if let Some(ref a) = adapter
                                    && !engine.list_adapters().iter().any(|info| &info.name == a)
                                {
                                    return Err(format!("unknown PEFT adapter `{a}`"));
                                }
                                if let Some(ref c) = cartridge
                                    && !engine.list_cartridges().iter().any(|info| &info.name == c)
                                {
                                    return Err(format!("unknown cartridge `{c}`"));
                                }
                                engine
                                    .encode_chat_prompt(&messages)
                                    .map_err(|e| e.to_string())
                            })();
                            let prompt_ids = match precheck {
                                Ok(ids) => {
                                    if let Some(rtx) = ready_tx {
                                        let _ = rtx.send(Ok(()));
                                    }
                                    ids
                                }
                                Err(err) => {
                                    if let Some(rtx) = ready_tx {
                                        let _ = rtx.send(Err(err.clone()));
                                    }
                                    let _ = reply.send(Err(err));
                                    continue;
                                }
                            };

                            // Route base-model requests (no LoRA / cartridge) through the shared
                            // `ContinuousBatchEngine` so concurrent HTTP/SSE requests batch
                            // dynamically with Radix Prefix Caching (`clade:RFC-172`, `clade:DES-581`).
                            let use_continuous_batch = adapter.is_none() && cartridge.is_none();
                            if use_continuous_batch {
                                if batch_engine.is_none() {
                                    let max_len = engine
                                        .model()
                                        .config()
                                        .max_position_embeddings
                                        .clamp(512, 4096);
                                    let cfg = ContinuousBatchConfig {
                                        max_num_seqs: 32,
                                        max_num_batched_tokens: 2048,
                                        max_model_len: max_len,
                                        gpu_memory_utilization: 0.50,
                                        enable_prefix_cache: true,
                                        ..ContinuousBatchConfig::default()
                                    };
                                    match ContinuousBatchEngine::new(Arc::clone(engine.model()), cfg)
                                    {
                                        Ok(cb) => batch_engine = Some(cb),
                                        Err(err) => {
                                            tracing::warn!(
                                                error = %err,
                                                "ContinuousBatchEngine init failed; falling back to single-stream engine"
                                            );
                                        }
                                    }
                                }
                                if let Some(ref mut cb) = batch_engine
                                    && prompt_ids.len() < cb.config().max_model_len
                                {
                                    run_serve_continuous_batch(
                                        cb,
                                        &engine,
                                        &mut rx,
                                        &mut deferred_cmds,
                                        &stopped_worker,
                                        prompt_ids,
                                        params,
                                        seed,
                                        stream_tx,
                                        reply,
                                    );
                                    continue;
                                }
                            }

                            let res = (|| -> Result<GenerateResult, String> {
                                let prompt_tokens = prompt_ids.len();
                                let rollout = engine
                                    .generate_stream(
                                        &prompt_ids,
                                        &params,
                                        adapter.as_deref(),
                                        cartridge.as_deref(),
                                        seed,
                                        |_tid, delta| {
                                            if stopped_worker.load(Ordering::Acquire) {
                                                return false;
                                            }
                                            if let Some(ref tx) = stream_tx {
                                                if delta.is_empty() {
                                                    return !tx.is_closed();
                                                }
                                                return tx
                                                    .send(StreamTokenEvent {
                                                        delta: delta.to_owned(),
                                                        finished: false,
                                                        finish_reason: None,
                                                        prompt_tokens,
                                                        completion_tokens: 0,
                                                    })
                                                    .is_ok();
                                            }
                                            true
                                        },
                                    )
                                    .map_err(|e| e.to_string())?;
                                let completion_tokens = rollout.completion_ids.len();
                                let text = engine
                                    .model()
                                    .tokenizer()
                                    .decode(&rollout.completion_ids, true)
                                    .map_err(|e| e.to_string())?;
                                let finish_reason = if rollout.finished_eos {
                                    "stop".to_owned()
                                } else {
                                    "length".to_owned()
                                };
                                if let Some(ref tx) = stream_tx {
                                    let _ = tx.send(StreamTokenEvent {
                                        delta: String::new(),
                                        finished: true,
                                        finish_reason: Some(finish_reason.clone()),
                                        prompt_tokens,
                                        completion_tokens,
                                    });
                                }
                                Ok(GenerateResult {
                                    text,
                                    prompt_tokens,
                                    completion_tokens,
                                    finish_reason,
                                })
                            })();
                            let _ = reply.send(res);
                        }
                        ActorCmd::Route {
                            router_name,
                            prompt,
                            lambda,
                            reply,
                        } => {
                            let res = (|| -> Result<RouteResponse, String> {
                                let (name, router) = if let Some(req_name) = router_name {
                                    let r = routers
                                        .get(&req_name)
                                        .ok_or_else(|| format!("unknown router `{req_name}`"))?;
                                    (req_name, r)
                                } else {
                                    routers
                                        .iter()
                                        .next()
                                        .map(|(k, v)| (k.clone(), v))
                                        .ok_or_else(|| "no ModelRouter registered".to_owned())?
                                };
                                let t0 = Instant::now();
                                let enc = engine
                                    .model()
                                    .tokenizer()
                                    .encode(prompt.as_str(), true)
                                    .map_err(|e| e.to_string())?;
                                let ids = enc.get_ids();
                                if ids.is_empty() {
                                    return Err("prompt tokenized to 0 tokens".to_owned());
                                }
                                let feats = extract_truncated_hidden(
                                    engine.model(),
                                    &[ids],
                                    router.truncate_layers,
                                )
                                .map_err(|e| e.to_string())?;
                                let feat = feats.first().ok_or_else(|| {
                                    "router hidden extractor returned empty output".to_owned()
                                })?;
                                let prediction =
                                    router.route(feat, lambda).map_err(|e| e.to_string())?;
                                Ok(RouteResponse {
                                    router: name,
                                    prediction,
                                    latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
                                })
                            })();
                            let _ = reply.send(res);
                        }
                        ActorCmd::Shutdown => break,
                    }
                }
                drop(batch_engine);
                drop(routers);
                drop(engine);
            })
            .map_err(|e| format!("failed to spawn Causal LM inference thread: {e}"))?;

        Ok(Self {
            model_id,
            allowed_artifact_root,
            tx,
            stopped,
            done,
        })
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
        // Try non-blocking enqueue first; fall back to awaiting space if the queue is saturated
        // while an in-flight generation winds down.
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
    ) -> Result<AdapterInfo, String> {
        let (reply, rx) = oneshot::channel();
        self.tx
            .send(ActorCmd::RegisterAdapter { name, dir, reply })
            .await
            .map_err(|_| "Causal LM inference actor stopped".to_owned())?;
        rx.await
            .map_err(|_| "Causal LM inference actor dropped reply".to_owned())?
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
        let (reply, rx) = oneshot::channel();
        self.tx
            .send(ActorCmd::Generate {
                messages,
                adapter,
                cartridge: None,
                params: SamplingParams {
                    max_new_tokens: max_new_tokens.clamp(1, 1024),
                    temperature: temperature.clamp(0.0, 2.0),
                    top_k: 0,
                    top_p: 0.95,
                    stop_token_ids: Vec::new(),
                },
                seed,
                ready_tx: None,
                stream_tx: None,
                reply,
            })
            .await
            .map_err(|_| "Causal LM inference actor stopped".to_owned())?;
        let out = rx
            .await
            .map_err(|_| "Causal LM inference actor dropped reply".to_owned())??;
        Ok(out.text)
    }
}

struct ActiveServeRequest {
    prompt_tokens: usize,
    completion_ids: Vec<u32>,
    decoded_prev: String,
    stream_tx: Option<mpsc::UnboundedSender<StreamTokenEvent>>,
    reply: oneshot::Sender<Result<GenerateResult, String>>,
}

fn enqueue_serve_request(
    cb: &mut ContinuousBatchEngine<tensa::DefaultBackend>,
    inflight: &mut HashMap<u64, ActiveServeRequest>,
    prompt_ids: Vec<u32>,
    params: SamplingParams,
    seed: u64,
    stream_tx: Option<mpsc::UnboundedSender<StreamTokenEvent>>,
    reply: oneshot::Sender<Result<GenerateResult, String>>,
) {
    let prompt_tokens = prompt_ids.len();
    match cb.submit(BatchRequest {
        prompt_ids,
        params,
        seed,
    }) {
        Ok(req_id) => {
            inflight.insert(
                req_id,
                ActiveServeRequest {
                    prompt_tokens,
                    completion_ids: Vec::new(),
                    decoded_prev: String::new(),
                    stream_tx,
                    reply,
                },
            );
        }
        Err(err) => {
            let _ = reply.send(Err(err.to_string()));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_serve_continuous_batch(
    cb: &mut ContinuousBatchEngine<tensa::DefaultBackend>,
    engine: &CausalLmInferenceEngine<tensa::DefaultBackend>,
    rx: &mut mpsc::Receiver<ActorCmd>,
    deferred_cmds: &mut VecDeque<ActorCmd>,
    stopped: &AtomicBool,
    first_prompt_ids: Vec<u32>,
    first_params: SamplingParams,
    first_seed: u64,
    first_stream_tx: Option<mpsc::UnboundedSender<StreamTokenEvent>>,
    first_reply: oneshot::Sender<Result<GenerateResult, String>>,
) {
    let mut inflight: HashMap<u64, ActiveServeRequest> = HashMap::new();
    let max_model_len = cb.config().max_model_len;
    let max_num_seqs = cb.config().max_num_seqs;

    enqueue_serve_request(
        cb,
        &mut inflight,
        first_prompt_ids,
        first_params,
        first_seed,
        first_stream_tx,
        first_reply,
    );

    while cb.has_pending() {
        // Dynamically absorb additional concurrent base-model requests arriving on `rx`.
        while inflight.len() < max_num_seqs {
            let Ok(next_cmd) = rx.try_recv() else {
                break;
            };
            match next_cmd {
                ActorCmd::Generate {
                    messages,
                    mut params,
                    adapter,
                    cartridge,
                    seed,
                    ready_tx,
                    stream_tx,
                    reply,
                } if adapter.is_none() && cartridge.is_none() => {
                    if params.stop_token_ids.is_empty() {
                        params
                            .stop_token_ids
                            .extend_from_slice(&engine.model().config().eos_token_ids);
                    }
                    match engine.encode_chat_prompt(&messages) {
                        Ok(ids) if ids.len() < max_model_len => {
                            if let Some(rtx) = ready_tx {
                                let _ = rtx.send(Ok(()));
                            }
                            enqueue_serve_request(
                                cb,
                                &mut inflight,
                                ids,
                                params,
                                seed,
                                stream_tx,
                                reply,
                            );
                        }
                        Ok(_) => {
                            deferred_cmds.push_back(ActorCmd::Generate {
                                messages,
                                params,
                                adapter,
                                cartridge,
                                seed,
                                ready_tx,
                                stream_tx,
                                reply,
                            });
                        }
                        Err(e) => {
                            let msg = e.to_string();
                            if let Some(rtx) = ready_tx {
                                let _ = rtx.send(Err(msg.clone()));
                            }
                            let _ = reply.send(Err(msg));
                        }
                    }
                }
                other => {
                    deferred_cmds.push_back(other);
                    if matches!(deferred_cmds.back(), Some(ActorCmd::Shutdown)) {
                        break;
                    }
                }
            }
        }

        if stopped.load(Ordering::Acquire) {
            for (req_id, state) in inflight.drain() {
                let _ = cb.cancel(req_id);
                let _ = state
                    .reply
                    .send(Err("Causal LM service shutting down".to_owned()));
            }
            break;
        }

        let tokenizer = engine.model().tokenizer();
        let step_res = cb.step_with_callback(|req_id, tok_id| {
            if stopped.load(Ordering::Acquire) {
                return false;
            }
            let Some(state) = inflight.get_mut(&req_id) else {
                return false;
            };
            state.completion_ids.push(tok_id);
            if let Some(ref tx) = state.stream_tx {
                let decoded_now = tokenizer
                    .decode(&state.completion_ids, true)
                    .unwrap_or_default();
                let delta = decoded_now
                    .strip_prefix(&state.decoded_prev)
                    .unwrap_or(&decoded_now);
                let keep = if delta.is_empty() {
                    !tx.is_closed()
                } else {
                    tx.send(StreamTokenEvent {
                        delta: delta.to_owned(),
                        finished: false,
                        finish_reason: None,
                        prompt_tokens: state.prompt_tokens,
                        completion_tokens: 0,
                    })
                    .is_ok()
                };
                state.decoded_prev = decoded_now;
                return keep;
            }
            true
        });

        match step_res {
            Ok(completed) => {
                for item in completed {
                    let Some(state) = inflight.remove(&item.request_id) else {
                        continue;
                    };
                    let completion_tokens = item.completion_ids.len();
                    let text_res = tokenizer
                        .decode(&item.completion_ids, true)
                        .map_err(|e| e.to_string());
                    let finish_reason = match item.finish_reason {
                        FinishReason::Stop => "stop".to_owned(),
                        FinishReason::Length => "length".to_owned(),
                        FinishReason::Cancelled => "stop".to_owned(),
                    };
                    if let Some(ref tx) = state.stream_tx {
                        let _ = tx.send(StreamTokenEvent {
                            delta: String::new(),
                            finished: true,
                            finish_reason: Some(finish_reason.clone()),
                            prompt_tokens: state.prompt_tokens,
                            completion_tokens,
                        });
                    }
                    let res = text_res.map(|text| GenerateResult {
                        text,
                        prompt_tokens: state.prompt_tokens,
                        completion_tokens,
                        finish_reason,
                    });
                    let _ = state.reply.send(res);
                }
            }
            Err(err) => {
                let msg = err.to_string();
                for (req_id, state) in inflight.drain() {
                    let _ = cb.cancel(req_id);
                    let _ = state.reply.send(Err(msg.clone()));
                }
                break;
            }
        }
    }
}

/// Validates and optionally sandboxes a user-supplied artifact directory path.
#[allow(clippy::disallowed_methods)]
fn validate_artifact_path(
    raw: &str,
    allowed_root: Option<&FsPath>,
) -> Result<PathBuf, (StatusCode, String)> {
    if raw.is_empty() || raw.len() > MAX_PATH_BYTES || raw.contains('\0') {
        return Err((
            StatusCode::BAD_REQUEST,
            "path must be non-empty, <= 512 bytes, and contain no NUL bytes".to_owned(),
        ));
    }
    let candidate = PathBuf::from(raw);
    for comp in candidate.components() {
        if matches!(comp, Component::ParentDir) {
            return Err((
                StatusCode::BAD_REQUEST,
                "path traversal (`..`) is forbidden".to_owned(),
            ));
        }
    }
    let canonical = std::fs::canonicalize(&candidate).map_err(|e| {
        (
            StatusCode::BAD_REQUEST,
            format!("artifact directory `{raw}` is not accessible: {e}"),
        )
    })?;
    if !canonical.is_dir() {
        return Err((
            StatusCode::BAD_REQUEST,
            format!("artifact path `{raw}` must be a directory"),
        ));
    }
    if let Some(root) = allowed_root {
        let canonical_root = std::fs::canonicalize(root).map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("server artifact root misconfigured: {e}"),
            )
        })?;
        if !canonical.starts_with(&canonical_root) {
            return Err((
                StatusCode::FORBIDDEN,
                format!(
                    "artifact path `{raw}` escapes allowed root `{}`",
                    canonical_root.display()
                ),
            ));
        }
    }
    Ok(canonical)
}

// ---------------------------------------------------------------------------
// HTTP Request / Response Schemas
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct OpenAiMessage {
    role: String,
    content: String,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
struct LmStreamOptions {
    #[serde(default)]
    include_usage: bool,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct LmChatRequest {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<OpenAiMessage>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stream_options: Option<LmStreamOptions>,
    #[serde(default)]
    adapter: Option<String>,
    #[serde(default)]
    cartridge: Option<String>,
    #[serde(default)]
    #[allow(dead_code)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    #[allow(dead_code)]
    stop: Option<serde_json::Value>,
    #[serde(default)]
    #[allow(dead_code)]
    n: Option<usize>,
    #[serde(default)]
    #[allow(dead_code)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    #[allow(dead_code)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    #[allow(dead_code)]
    user: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct RegisterArtifactRequest {
    name: String,
    path: String,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct RouteRequest {
    prompt: String,
    #[serde(default)]
    router: Option<String>,
    #[serde(default = "default_lambda")]
    lambda: f32,
}

const fn default_lambda() -> f32 {
    0.2
}

/// Builds the `/v1` router for dense Causal LM inference, hot LoRA/Cartridge registration, and
/// Model Router decisions.
///
/// When `mount_openai_chat_root` is `true` (i.e., no Qwen4 chat state is active), also mounts
/// `POST /chat/completions` directly so OpenAI SDKs work without changing the endpoint path.
pub fn build_causal_lm_v1_router(state: TensaServerState, mount_openai_chat_root: bool) -> Router {
    let mut r = Router::new()
        .route("/lm/models", get(get_lm_models))
        .route("/lm/chat/completions", post(chat_completions))
        .route("/lm/adapters", get(list_adapters).post(register_adapter))
        .route("/lm/adapters/{name}", delete(remove_adapter))
        .route(
            "/lm/cartridges",
            get(list_cartridges).post(register_cartridge),
        )
        .route("/lm/cartridges/{name}", delete(remove_cartridge))
        .route("/route", post(route_query));
    if mount_openai_chat_root {
        r = r.route("/chat/completions", post(chat_completions));
    }
    r.with_state(state)
}

fn require_service(state: &TensaServerState) -> Result<Arc<CausalLmService>, Response> {
    crate::causal_lm_service(state).ok_or_else(|| {
        api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "causal_lm_unconfigured",
            "no Causal LM model configured; start `tensa serve --lm-model <dir>`",
        )
    })
}

async fn get_lm_models(State(state): State<TensaServerState>) -> Response {
    let svc = match require_service(&state) {
        Ok(s) => s,
        Err(resp) => return resp,
    };
    let (tx, rx) = oneshot::channel();
    if svc.tx.send(ActorCmd::Status { reply: tx }).await.is_err() {
        return api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "actor_stopped",
            "Causal LM worker exited",
        );
    }
    match rx.await {
        Ok(status) => (StatusCode::OK, Json(status)).into_response(),
        Err(_) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "actor_stopped",
            "Causal LM worker dropped status reply",
        ),
    }
}

async fn list_adapters(State(state): State<TensaServerState>) -> Response {
    let svc = match require_service(&state) {
        Ok(s) => s,
        Err(resp) => return resp,
    };
    let (tx, rx) = oneshot::channel();
    if svc.tx.send(ActorCmd::Status { reply: tx }).await.is_err() {
        return api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "actor_stopped",
            "Causal LM worker exited",
        );
    }
    match rx.await {
        Ok(status) => (
            StatusCode::OK,
            Json(serde_json::json!({ "adapters": status.adapters })),
        )
            .into_response(),
        Err(_) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "actor_stopped",
            "Causal LM worker dropped reply",
        ),
    }
}

async fn register_adapter(
    State(state): State<TensaServerState>,
    Json(req): Json<RegisterArtifactRequest>,
) -> Response {
    let svc = match require_service(&state) {
        Ok(s) => s,
        Err(resp) => return resp,
    };
    if let Err(e) = validate_registry_name(&req.name) {
        return api_error(StatusCode::BAD_REQUEST, "invalid_name", e.to_string());
    }
    let dir = match validate_artifact_path(&req.path, svc.allowed_artifact_root.as_deref()) {
        Ok(d) => d,
        Err((code, msg)) => return api_error(code, "invalid_path", msg),
    };
    let (tx, rx) = oneshot::channel();
    if svc
        .tx
        .send(ActorCmd::RegisterAdapter {
            name: req.name,
            dir,
            reply: tx,
        })
        .await
        .is_err()
    {
        return api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "actor_stopped",
            "Causal LM worker exited",
        );
    }
    match rx.await {
        Ok(Ok(info)) => (StatusCode::CREATED, Json(info)).into_response(),
        Ok(Err(e)) => api_error(StatusCode::BAD_REQUEST, "adapter_load_failed", e),
        Err(_) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "actor_stopped",
            "Causal LM worker dropped reply",
        ),
    }
}

async fn remove_adapter(
    State(state): State<TensaServerState>,
    Path(name): Path<String>,
) -> Response {
    let svc = match require_service(&state) {
        Ok(s) => s,
        Err(resp) => return resp,
    };
    if let Err(e) = validate_registry_name(&name) {
        return api_error(StatusCode::BAD_REQUEST, "invalid_name", e.to_string());
    }
    let (tx, rx) = oneshot::channel();
    if svc
        .tx
        .send(ActorCmd::RemoveAdapter {
            name: name.clone(),
            reply: tx,
        })
        .await
        .is_err()
    {
        return api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "actor_stopped",
            "Causal LM worker exited",
        );
    }
    match rx.await {
        Ok(true) => (
            StatusCode::OK,
            Json(serde_json::json!({ "deleted": true, "name": name })),
        )
            .into_response(),
        Ok(false) => api_error(
            StatusCode::NOT_FOUND,
            "adapter_not_found",
            format!("adapter `{name}` is not registered"),
        ),
        Err(_) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "actor_stopped",
            "Causal LM worker dropped reply",
        ),
    }
}

async fn list_cartridges(State(state): State<TensaServerState>) -> Response {
    let svc = match require_service(&state) {
        Ok(s) => s,
        Err(resp) => return resp,
    };
    let (tx, rx) = oneshot::channel();
    if svc.tx.send(ActorCmd::Status { reply: tx }).await.is_err() {
        return api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "actor_stopped",
            "Causal LM worker exited",
        );
    }
    match rx.await {
        Ok(status) => (
            StatusCode::OK,
            Json(serde_json::json!({ "cartridges": status.cartridges })),
        )
            .into_response(),
        Err(_) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "actor_stopped",
            "Causal LM worker dropped reply",
        ),
    }
}

async fn register_cartridge(
    State(state): State<TensaServerState>,
    Json(req): Json<RegisterArtifactRequest>,
) -> Response {
    let svc = match require_service(&state) {
        Ok(s) => s,
        Err(resp) => return resp,
    };
    if let Err(e) = validate_registry_name(&req.name) {
        return api_error(StatusCode::BAD_REQUEST, "invalid_name", e.to_string());
    }
    let dir = match validate_artifact_path(&req.path, svc.allowed_artifact_root.as_deref()) {
        Ok(d) => d,
        Err((code, msg)) => return api_error(code, "invalid_path", msg),
    };
    let (tx, rx) = oneshot::channel();
    if svc
        .tx
        .send(ActorCmd::RegisterCartridge {
            name: req.name,
            dir,
            reply: tx,
        })
        .await
        .is_err()
    {
        return api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "actor_stopped",
            "Causal LM worker exited",
        );
    }
    match rx.await {
        Ok(Ok(info)) => (StatusCode::CREATED, Json(info)).into_response(),
        Ok(Err(e)) => api_error(StatusCode::BAD_REQUEST, "cartridge_load_failed", e),
        Err(_) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "actor_stopped",
            "Causal LM worker dropped reply",
        ),
    }
}

async fn remove_cartridge(
    State(state): State<TensaServerState>,
    Path(name): Path<String>,
) -> Response {
    let svc = match require_service(&state) {
        Ok(s) => s,
        Err(resp) => return resp,
    };
    if let Err(e) = validate_registry_name(&name) {
        return api_error(StatusCode::BAD_REQUEST, "invalid_name", e.to_string());
    }
    let (tx, rx) = oneshot::channel();
    if svc
        .tx
        .send(ActorCmd::RemoveCartridge {
            name: name.clone(),
            reply: tx,
        })
        .await
        .is_err()
    {
        return api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "actor_stopped",
            "Causal LM worker exited",
        );
    }
    match rx.await {
        Ok(true) => (
            StatusCode::OK,
            Json(serde_json::json!({ "deleted": true, "name": name })),
        )
            .into_response(),
        Ok(false) => api_error(
            StatusCode::NOT_FOUND,
            "cartridge_not_found",
            format!("cartridge `{name}` is not registered"),
        ),
        Err(_) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "actor_stopped",
            "Causal LM worker dropped reply",
        ),
    }
}

async fn route_query(
    State(state): State<TensaServerState>,
    Json(req): Json<RouteRequest>,
) -> Response {
    let svc = match require_service(&state) {
        Ok(s) => s,
        Err(resp) => return resp,
    };
    if req.prompt.is_empty() || req.prompt.len() > MAX_PROMPT_BYTES {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_prompt",
            "prompt must be non-empty and <= 256 KiB",
        );
    }
    if !req.lambda.is_finite() || req.lambda < 0.0 {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_lambda",
            "lambda must be finite and >= 0.0",
        );
    }
    if let Some(ref rname) = req.router
        && let Err(e) = validate_registry_name(rname)
    {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_router_name",
            e.to_string(),
        );
    }
    let (tx, rx) = oneshot::channel();
    if svc
        .tx
        .send(ActorCmd::Route {
            router_name: req.router,
            prompt: req.prompt,
            lambda: req.lambda,
            reply: tx,
        })
        .await
        .is_err()
    {
        return api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "actor_stopped",
            "Causal LM worker exited",
        );
    }
    match rx.await {
        Ok(Ok(resp)) => (StatusCode::OK, Json(resp)).into_response(),
        Ok(Err(e)) => api_error(StatusCode::BAD_REQUEST, "route_failed", e),
        Err(_) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "actor_stopped",
            "Causal LM worker dropped reply",
        ),
    }
}

async fn chat_completions(
    State(state): State<TensaServerState>,
    Json(req): Json<LmChatRequest>,
) -> Response {
    let svc = match require_service(&state) {
        Ok(s) => s,
        Err(resp) => return resp,
    };
    chat_for_service(&svc, req).await
}

/// OpenAI-compatible chat dispatch against a hot-mounted training adapter service, tolerating
/// standard OpenAI optional parameters (`stream_options`, `reasoning_effort`, `stop`, etc.) sent
/// by Studio Chat and third-party OpenAI SDKs.
pub(crate) async fn chat_for_mounted_adapter(
    svc: &CausalLmService,
    body: serde_json::Value,
    response_model: String,
    forced_adapter: Option<String>,
    default_system_prompt: Option<String>,
) -> Response {
    let Some(obj) = body.as_object() else {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request",
            "chat completions body must be a JSON object",
        );
    };
    let Some(raw_msgs) = obj.get("messages").and_then(serde_json::Value::as_array) else {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_messages",
            "`messages` array is required",
        );
    };
    let mut messages = Vec::with_capacity(raw_msgs.len() + 1);
    for item in raw_msgs {
        let role = item
            .get("role")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("user")
            .to_owned();
        let content = match item.get("content") {
            Some(serde_json::Value::String(s)) => s.clone(),
            Some(serde_json::Value::Array(parts)) => parts
                .iter()
                .filter_map(|p| {
                    p.get("text")
                        .and_then(serde_json::Value::as_str)
                        .or_else(|| p.as_str())
                })
                .collect::<Vec<_>>()
                .join("\n"),
            _ => String::new(),
        };
        messages.push(OpenAiMessage { role, content });
    }
    if !messages.iter().any(|m| m.role == "system")
        && let Some(sys) = default_system_prompt
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
    {
        messages.insert(
            0,
            OpenAiMessage {
                role: "system".to_owned(),
                content: sys.to_owned(),
            },
        );
    }

    let max_tokens = obj
        .get("max_tokens")
        .or_else(|| obj.get("max_completion_tokens"))
        .and_then(serde_json::Value::as_u64)
        .and_then(|v| usize::try_from(v).ok());
    let temperature = obj
        .get("temperature")
        .and_then(serde_json::Value::as_f64)
        .map(|v| v as f32);
    let top_p = obj
        .get("top_p")
        .and_then(serde_json::Value::as_f64)
        .map(|v| v as f32);
    let top_k = obj
        .get("top_k")
        .and_then(serde_json::Value::as_u64)
        .and_then(|v| usize::try_from(v).ok());
    let seed = obj.get("seed").and_then(serde_json::Value::as_u64);
    let stream = obj
        .get("stream")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    let stream_options = obj
        .get("stream_options")
        .and_then(|v| serde_json::from_value::<LmStreamOptions>(v.clone()).ok());

    let req = LmChatRequest {
        model: Some(response_model),
        messages,
        max_tokens,
        temperature,
        top_p,
        top_k,
        seed,
        stream,
        stream_options,
        reasoning_effort: None,
        stop: None,
        n: None,
        frequency_penalty: None,
        presence_penalty: None,
        user: None,
        adapter: forced_adapter,
        cartridge: None,
    };
    chat_for_service(svc, req).await
}

#[allow(clippy::too_many_lines)]
pub(crate) async fn chat_for_service(svc: &CausalLmService, req: LmChatRequest) -> Response {
    if req.messages.is_empty() || req.messages.len() > MAX_MESSAGES {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_messages",
            format!("messages must contain 1..={MAX_MESSAGES} entries"),
        );
    }
    let total_bytes: usize = req.messages.iter().map(|m| m.content.len()).sum();
    if total_bytes > MAX_PROMPT_BYTES {
        return api_error(
            StatusCode::BAD_REQUEST,
            "prompt_too_large",
            "combined message content exceeds 256 KiB limit",
        );
    }
    let max_new_tokens = req.max_tokens.unwrap_or(256);
    if max_new_tokens == 0 || max_new_tokens > MAX_NEW_TOKENS_CAP {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_max_tokens",
            format!("max_tokens must be in 1..={MAX_NEW_TOKENS_CAP}"),
        );
    }
    let temperature = req.temperature.unwrap_or(0.0);
    if !temperature.is_finite() || !(0.0..=5.0).contains(&temperature) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_temperature",
            "temperature must be finite and in [0.0, 5.0]",
        );
    }
    let top_p = req.top_p.unwrap_or(1.0);
    if !top_p.is_finite() || !(0.0..=1.0).contains(&top_p) || top_p == 0.0 {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_top_p",
            "top_p must be finite and in (0.0, 1.0]",
        );
    }

    // Resolve optional adapter from either explicit `adapter` field or `model: "base:adapter"`.
    let adapter = if let Some(a) = req.adapter {
        Some(a)
    } else if let Some(ref m) = req.model {
        if m == svc.model_id() {
            None
        } else if let Some(suffix) = m
            .strip_prefix(svc.model_id())
            .and_then(|s| s.strip_prefix(':'))
        {
            Some(suffix.to_owned())
        } else {
            // Retain the legacy single-service endpoint's permissive base name.
            m.split_once(':').map(|(_, a)| a.to_owned())
        }
    } else {
        None
    };
    if let Some(ref a) = adapter
        && let Err(e) = validate_registry_name(a)
    {
        return api_error(StatusCode::BAD_REQUEST, "invalid_adapter", e.to_string());
    }
    if let Some(ref c) = req.cartridge
        && let Err(e) = validate_registry_name(c)
    {
        return api_error(StatusCode::BAD_REQUEST, "invalid_cartridge", e.to_string());
    }

    let messages: Vec<ChatMessage> = req
        .messages
        .into_iter()
        .map(|m| ChatMessage {
            role: m.role,
            content: m.content,
        })
        .collect();
    let params = SamplingParams {
        max_new_tokens,
        temperature,
        top_k: req.top_k.unwrap_or(0),
        top_p,
        stop_token_ids: Vec::new(),
    };
    let seed = req.seed.unwrap_or(42);
    let resp_model = req.model.unwrap_or_else(|| svc.model_id.clone());
    let completion_id = format!("chatcmpl-{}", &Uuid::new_v4().simple().to_string()[..16]);
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());

    if req.stream {
        let (stx, srx) = mpsc::unbounded_channel::<StreamTokenEvent>();
        let (ready_tx, ready_rx) = oneshot::channel();
        let (reply_tx, _reply_rx) = oneshot::channel();
        if svc
            .tx
            .send(ActorCmd::Generate {
                messages,
                params,
                adapter,
                cartridge: req.cartridge,
                seed,
                ready_tx: Some(ready_tx),
                stream_tx: Some(stx),
                reply: reply_tx,
            })
            .await
            .is_err()
        {
            return api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "actor_stopped",
                "Causal LM worker exited",
            );
        }
        match ready_rx.await {
            Ok(Ok(())) => {}
            Ok(Err(e)) => return api_error(StatusCode::BAD_REQUEST, "generation_failed", e),
            Err(_) => {
                return api_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "actor_stopped",
                    "Causal LM worker dropped precheck reply",
                );
            }
        }

        #[derive(Clone, Copy)]
        enum SsePhase {
            Streaming,
            SendDone,
            Closed,
        }

        let include_usage = req.stream_options.is_none_or(|s| s.include_usage);
        let sse_stream = stream::unfold(
            (
                srx,
                SsePhase::Streaming,
                completion_id,
                resp_model,
                created,
                include_usage,
            ),
            |(mut rx, phase, cid, model_name, ts, emit_usage)| async move {
                match phase {
                    SsePhase::Closed => None,
                    SsePhase::SendDone => Some((
                        Ok::<Event, Infallible>(Event::default().data("[DONE]")),
                        (rx, SsePhase::Closed, cid, model_name, ts, emit_usage),
                    )),
                    SsePhase::Streaming => match rx.recv().await {
                        Some(ev) if ev.finished => {
                            let mut chunk = serde_json::json!({
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": ts,
                                "model": model_name,
                                "choices": [{
                                    "index": 0,
                                    "delta": {},
                                    "finish_reason": ev.finish_reason,
                                }],
                            });
                            if emit_usage && let Some(obj) = chunk.as_object_mut() {
                                obj.insert(
                                    "usage".to_owned(),
                                    serde_json::json!({
                                        "prompt_tokens": ev.prompt_tokens,
                                        "completion_tokens": ev.completion_tokens,
                                        "total_tokens": ev.prompt_tokens + ev.completion_tokens,
                                    }),
                                );
                            }
                            Some((
                                Ok::<Event, Infallible>(Event::default().data(chunk.to_string())),
                                (rx, SsePhase::SendDone, cid, model_name, ts, emit_usage),
                            ))
                        }
                        Some(ev) => {
                            let chunk = serde_json::json!({
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": ts,
                                "model": model_name,
                                "choices": [{
                                    "index": 0,
                                    "delta": { "content": ev.delta },
                                    "finish_reason": serde_json::Value::Null,
                                }]
                            });
                            Some((
                                Ok::<Event, Infallible>(Event::default().data(chunk.to_string())),
                                (rx, SsePhase::Streaming, cid, model_name, ts, emit_usage),
                            ))
                        }
                        None => Some((
                            Ok::<Event, Infallible>(Event::default().data("[DONE]")),
                            (rx, SsePhase::Closed, cid, model_name, ts, emit_usage),
                        )),
                    },
                }
            },
        );
        return Sse::new(sse_stream)
            .keep_alive(KeepAlive::default())
            .into_response();
    }

    let (reply_tx, reply_rx) = oneshot::channel();
    if svc
        .tx
        .send(ActorCmd::Generate {
            messages,
            params,
            adapter,
            cartridge: req.cartridge,
            seed,
            ready_tx: None,
            stream_tx: None,
            reply: reply_tx,
        })
        .await
        .is_err()
    {
        return api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "actor_stopped",
            "Causal LM worker exited",
        );
    }

    match reply_rx.await {
        Ok(Ok(gen_res)) => (
            StatusCode::OK,
            Json(serde_json::json!({
                "id": completion_id,
                "object": "chat.completion",
                "created": created,
                "model": resp_model,
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": gen_res.text,
                    },
                    "finish_reason": gen_res.finish_reason,
                }],
                "usage": {
                    "prompt_tokens": gen_res.prompt_tokens,
                    "completion_tokens": gen_res.completion_tokens,
                    "total_tokens": gen_res.prompt_tokens + gen_res.completion_tokens,
                }
            })),
        )
            .into_response(),
        Ok(Err(e)) => api_error(StatusCode::BAD_REQUEST, "generation_failed", e),
        Err(_) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "actor_stopped",
            "Causal LM worker dropped reply",
        ),
    }
}

#[cfg(test)]
#[allow(clippy::disallowed_methods)]
mod tests {
    use super::*;

    #[test]
    fn test_should_reject_path_traversal_and_escape_outside_allowed_root() {
        let tmp = tempfile::tempdir().expect("tmp");
        let allowed = tmp.path().join("allowed");
        let outside = tmp.path().join("outside");
        std::fs::create_dir_all(&allowed).expect("allowed");
        std::fs::create_dir_all(&outside).expect("outside");

        let traversal = validate_artifact_path("../etc", Some(&allowed));
        assert!(matches!(traversal, Err((StatusCode::BAD_REQUEST, _))));

        let escaped = validate_artifact_path(outside.to_str().expect("utf8"), Some(&allowed));
        assert!(matches!(escaped, Err((StatusCode::FORBIDDEN, _))));

        let ok = validate_artifact_path(allowed.to_str().expect("utf8"), Some(&allowed));
        assert!(ok.is_ok());
    }

    #[test]
    fn test_should_deserialize_openai_stream_options_and_optional_fields() {
        let payload = serde_json::json!({
            "model": "qwen3-1.7b-bf16",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 32,
            "temperature": 0.0,
            "stream": true,
            "stream_options": {"include_usage": true},
            "reasoning_effort": "low",
            "stop": ["\n\n"],
            "n": 1,
            "frequency_penalty": 0.0,
            "presence_penalty": 0.0,
            "user": "bench"
        });
        let req: LmChatRequest = serde_json::from_value(payload).expect("deserialize");
        assert!(req.stream);
        assert_eq!(
            req.stream_options,
            Some(LmStreamOptions {
                include_usage: true
            })
        );
    }
}

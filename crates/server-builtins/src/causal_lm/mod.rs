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

mod batch;
mod handlers;

use std::{
    collections::{BTreeMap, VecDeque},
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::Instant,
};

use serde::{Deserialize, Serialize};
use tensa_lm_train::{
    AdapterInfo, BaseQuantMode, CartridgeInfo, CausalLmInferenceEngine, CausalLmModel, ChatMessage,
    ContinuousBatchConfig, ContinuousBatchEngine, ModelRouter, RouterPrediction, SamplingParams,
    extract_truncated_hidden, validate_registry_name,
};
use tokio::sync::{mpsc, oneshot, watch};

use self::batch::run_serve_continuous_batch;
pub use self::handlers::build_causal_lm_v1_router;
pub(crate) use self::handlers::{chat_for_mounted_adapter, chat_for_service};

const ACTOR_QUEUE_CAP: usize = 32;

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

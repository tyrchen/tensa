//! Dedicated OS-thread native Metal inference actor (`InferenceEngine`).
//!
//! `InferenceEngine` isolates [`VoxCpm2Model`] onto one dedicated OS worker thread to serialize
//! GPU command buffers, manage idle weight unloading, and communicate with async callers via
//! bounded `tokio::sync::mpsc` and `oneshot` channels.

use std::{
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
};

use tokio::sync::{mpsc, oneshot};
use tracing::{error, info, warn};

use crate::core::{
    error::{Result, VoxCpmError},
    model::{AudioChunk, GenerationStats, SynthesisRequest, VoxCpm2Model},
};

/// Default bounded request queue depth for backpressure.
pub const DEFAULT_QUEUE_CAPACITY: usize = 16;

/// Event emitted on a streaming synthesis subscription.
#[derive(Debug)]
pub enum StreamEvent {
    /// One 48 kHz mono PCM audio chunk.
    Chunk(AudioChunk),
    /// Synthesis completed normally with telemetry stats.
    Done(GenerationStats),
    /// Synthesis failed with an error.
    Error(VoxCpmError),
}

enum WorkerCommand {
    Synthesize {
        request: Box<SynthesisRequest>,
        reply: oneshot::Sender<Result<(Vec<f32>, GenerationStats)>>,
    },
    SynthesizeStream {
        request: Box<SynthesisRequest>,
        stream_tx: mpsc::Sender<StreamEvent>,
    },
    Unload {
        reply: oneshot::Sender<bool>,
    },
    Shutdown,
}

/// Async handle to the dedicated-thread VoxCPM2 native Metal inference actor.
#[derive(Debug, Clone)]
pub struct InferenceEngine {
    tx: mpsc::Sender<WorkerCommand>,
    sample_rate: u32,
    model_id: String,
    lora_path: Option<PathBuf>,
    shutdown: Arc<AtomicBool>,
    loaded: Arc<AtomicBool>,
}

/// Guard returned alongside [`InferenceEngine`] that joins the worker thread on clean shutdown.
#[derive(Debug)]
pub struct EngineHandle {
    engine: InferenceEngine,
    join_handle: Option<JoinHandle<()>>,
}

impl EngineHandle {
    /// Borrow the cloneable async [`InferenceEngine`] handle.
    #[must_use]
    pub fn engine(&self) -> InferenceEngine {
        self.engine.clone()
    }

    /// Request graceful shutdown and wait for the Metal inference worker thread to exit cleanly.
    pub async fn shutdown(mut self) {
        self.engine.shutdown.store(true, Ordering::SeqCst);
        let _ = self.engine.tx.send(WorkerCommand::Shutdown).await;
        if let Some(handle) = self.join_handle.take() {
            let _ = tokio::task::spawn_blocking(move || {
                let _ = handle.join();
            })
            .await;
        }
    }
}

impl Drop for EngineHandle {
    fn drop(&mut self) {
        self.engine.shutdown.store(true, Ordering::SeqCst);
        let _ = self.engine.tx.try_send(WorkerCommand::Shutdown);
        if let Some(handle) = self.join_handle.take() {
            let _ = handle.join();
        }
    }
}

impl InferenceEngine {
    /// Spawn a dedicated OS thread that loads `model_spec` and services synthesis requests.
    pub async fn spawn(
        model_spec: impl Into<String>,
        queue_capacity: usize,
    ) -> Result<EngineHandle> {
        Self::spawn_with_lora(model_spec, None, queue_capacity).await
    }

    /// Spawn a dedicated OS thread that loads `model_spec` with an optional LoRA checkpoint
    /// (automatically re-applied after idle model reload) and services synthesis requests.
    pub async fn spawn_with_lora(
        model_spec: impl Into<String>,
        lora_path: Option<PathBuf>,
        queue_capacity: usize,
    ) -> Result<EngineHandle> {
        let model_id = model_spec.into();
        let queue_capacity = queue_capacity.max(1);
        let (tx, mut rx) = mpsc::channel::<WorkerCommand>(queue_capacity);
        let (ready_tx, ready_rx) = oneshot::channel::<Result<u32>>();
        let shutdown = Arc::new(AtomicBool::new(false));
        let worker_shutdown = Arc::clone(&shutdown);
        let loaded = Arc::new(AtomicBool::new(false));
        let worker_loaded = Arc::clone(&loaded);
        let worker_model_id = model_id.clone();
        let worker_lora_path = lora_path.clone();

        let join_handle = thread::Builder::new()
            .name("voxcpm-metal-worker".into())
            .spawn(move || {
                let mut model = match load_model_with_optional_lora(
                    &worker_model_id,
                    worker_lora_path.as_deref(),
                ) {
                    Ok(m) => {
                        let sr = m.sample_rate();
                        worker_loaded.store(true, Ordering::Release);
                        let _ = ready_tx.send(Ok(sr));
                        Some(m)
                    }
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };

                info!(model = %worker_model_id, "native Metal worker thread ready");

                while !worker_shutdown.load(Ordering::Relaxed) {
                    let Some(cmd) = rx.blocking_recv() else {
                        break;
                    };
                    match cmd {
                        WorkerCommand::Shutdown => break,
                        WorkerCommand::Unload { reply } => {
                            let was_loaded = model.take().is_some();
                            if was_loaded {
                                worker_loaded.store(false, Ordering::Release);
                                info!(
                                    model = %worker_model_id,
                                    "unloaded Metal model from memory (will auto-reload on next \
                                     request)"
                                );
                            }
                            let _ = reply.send(was_loaded);
                        }
                        WorkerCommand::Synthesize { request, reply } => {
                            let res = ensure_model_loaded(
                                &mut model,
                                &worker_model_id,
                                worker_lora_path.as_deref(),
                                &worker_loaded,
                            )
                            .and_then(|m| m.synthesize(&request));
                            let _ = reply.send(res);
                        }
                        WorkerCommand::SynthesizeStream { request, stream_tx } => {
                            let res = ensure_model_loaded(
                                &mut model,
                                &worker_model_id,
                                worker_lora_path.as_deref(),
                                &worker_loaded,
                            )
                            .and_then(|m| {
                                m.synthesize_streaming(&request, |chunk| {
                                    if worker_shutdown.load(Ordering::Relaxed) {
                                        return false;
                                    }
                                    stream_tx.blocking_send(StreamEvent::Chunk(chunk)).is_ok()
                                })
                            });
                            match res {
                                Ok(stats) => {
                                    let _ = stream_tx.blocking_send(StreamEvent::Done(stats));
                                }
                                Err(err) => {
                                    error!(error = %err, "streaming synthesis failed");
                                    let _ = stream_tx.blocking_send(StreamEvent::Error(err));
                                }
                            }
                        }
                    }
                }

                drop(model);
                worker_loaded.store(false, Ordering::Release);
                info!("native Metal worker thread stopped cleanly");
            })
            .map_err(|e| VoxCpmError::Io {
                path: None,
                source: e,
            })?;

        let sample_rate = ready_rx.await.map_err(|_| {
            VoxCpmError::WorkerClosed("worker terminated during model load".into())
        })??;

        let engine = Self {
            tx,
            sample_rate,
            model_id,
            lora_path,
            shutdown,
            loaded,
        };

        Ok(EngineHandle {
            engine,
            join_handle: Some(join_handle),
        })
    }

    /// Output sample rate of the loaded model (48 000 Hz for VoxCPM2).
    #[must_use]
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Model repository ID or local path loaded by this worker.
    #[must_use]
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    /// Optional LoRA checkpoint path attached to this worker.
    #[must_use]
    pub fn lora_path(&self) -> Option<&std::path::Path> {
        self.lora_path.as_deref()
    }

    /// Whether model weights are currently resident in GPU memory (`false` after [`Self::unload`]).
    #[must_use]
    pub fn is_loaded(&self) -> bool {
        self.loaded.load(Ordering::Acquire)
    }

    /// Drop the resident [`VoxCpm2Model`] and detach its Metal residency set to reclaim unified
    /// memory while keeping the worker thread alive.
    ///
    /// The model is reloaded transparently on the next [`Self::synthesize`] or
    /// [`Self::synthesize_stream`] call. Returns `true` if the model was loaded and has now been
    /// unloaded, or `false` if it was already unloaded.
    pub async fn unload(&self) -> Result<bool> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(WorkerCommand::Unload { reply: reply_tx })
            .await
            .map_err(|_| VoxCpmError::WorkerClosed("worker command channel closed".into()))?;
        reply_rx
            .await
            .map_err(|_| VoxCpmError::WorkerClosed("worker dropped unload response".into()))
    }

    /// Submit a non-streaming synthesis request and await the complete PCM audio + stats.
    pub async fn synthesize(
        &self,
        request: SynthesisRequest,
    ) -> Result<(Vec<f32>, GenerationStats)> {
        request.validate()?;
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(WorkerCommand::Synthesize {
                request: Box::new(request),
                reply: reply_tx,
            })
            .await
            .map_err(|_| VoxCpmError::WorkerClosed("worker command channel closed".into()))?;

        reply_rx.await.map_err(|_| {
            warn!("worker dropped reply channel before completing synthesis");
            VoxCpmError::WorkerClosed("worker dropped synthesis response".into())
        })?
    }

    /// Submit a streaming synthesis request and receive incremental 48 kHz PCM chunks.
    pub async fn synthesize_stream(
        &self,
        request: SynthesisRequest,
        buffer_chunks: usize,
    ) -> Result<mpsc::Receiver<StreamEvent>> {
        request.validate()?;
        let (stream_tx, stream_rx) = mpsc::channel(buffer_chunks.max(2));
        self.tx
            .send(WorkerCommand::SynthesizeStream {
                request: Box::new(request),
                stream_tx,
            })
            .await
            .map_err(|_| VoxCpmError::WorkerClosed("worker command channel closed".into()))?;
        Ok(stream_rx)
    }
}

fn load_model_with_optional_lora(
    model_id: &str,
    lora_path: Option<&std::path::Path>,
) -> Result<VoxCpm2Model> {
    let mut model = VoxCpm2Model::from_pretrained(model_id)?;
    if let Some(lora) = lora_path {
        model.load_lora(lora)?;
    }
    Ok(model)
}

fn ensure_model_loaded<'a>(
    slot: &'a mut Option<VoxCpm2Model>,
    model_id: &str,
    lora_path: Option<&std::path::Path>,
    loaded: &AtomicBool,
) -> Result<&'a VoxCpm2Model> {
    if slot.is_none() {
        info!(model = %model_id, "reloading native Metal model on demand");
        let model = load_model_with_optional_lora(model_id, lora_path)?;
        *slot = Some(model);
        loaded.store(true, Ordering::Release);
    }
    slot.as_ref()
        .ok_or_else(|| VoxCpmError::WorkerClosed("model slot unexpectedly empty".into()))
}

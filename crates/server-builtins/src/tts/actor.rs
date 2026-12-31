//! Dedicated `voxcpm-tts-gpu` OS worker thread, [`LoadedVoxCpm`], and [`VoxCpmLoader`].

use std::{
    any::Any,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
};

use tensa_core::Backend;
use tensa_runtime::{
    LoadedModel, ModelCapability, ModelDescriptor, ModelLoader, Result as RuntimeResult,
    RuntimeError,
};
use tensa_voxcpm::core::{GenerationStats, StreamEvent, SynthesisRequest, VoxCpm2Model};
use tokio::sync::{mpsc, oneshot};

/// Commands handled by the dedicated `voxcpm-tts-gpu` OS worker thread.
enum TtsCommand {
    Synthesize {
        request: Box<SynthesisRequest>,
        reply: oneshot::Sender<Result<(Vec<f32>, GenerationStats), String>>,
    },
    SynthesizeStream {
        request: Box<SynthesisRequest>,
        stream_tx: mpsc::Sender<StreamEvent>,
    },
    Shutdown,
}

/// Cloneable async handle to an active VoxCPM2 GPU worker thread.
#[derive(Debug, Clone)]
pub struct TtsActorHandle {
    tx: mpsc::Sender<TtsCommand>,
    sample_rate: u32,
    model_id: String,
}

impl TtsActorHandle {
    /// Output PCM sample rate in Hz (48 000 for VoxCPM2).
    #[must_use]
    pub const fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Model identifier reported by this worker.
    #[must_use]
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    /// Synthesizes full mono `f32` PCM samples on the GPU worker thread.
    pub async fn synthesize(
        &self,
        request: SynthesisRequest,
    ) -> Result<(Vec<f32>, GenerationStats), String> {
        let (tx, rx) = oneshot::channel();
        self.tx
            .send(TtsCommand::Synthesize {
                request: Box::new(request),
                reply: tx,
            })
            .await
            .map_err(|_| "TTS GPU worker stopped".to_owned())?;
        rx.await
            .map_err(|_| "TTS GPU worker dropped reply".to_owned())?
    }

    /// Starts streaming chunked synthesis on the GPU worker thread.
    pub async fn synthesize_stream(
        &self,
        request: SynthesisRequest,
    ) -> Result<mpsc::Receiver<StreamEvent>, String> {
        let (stream_tx, stream_rx) = mpsc::channel(8);
        self.tx
            .send(TtsCommand::SynthesizeStream {
                request: Box::new(request),
                stream_tx,
            })
            .await
            .map_err(|_| "TTS GPU worker stopped".to_owned())?;
        Ok(stream_rx)
    }
}

/// Resident VoxCPM2 synthesis engine registered inside [`tensa_runtime::ModelManager`].
///
/// Dropping this handle signals explicit shutdown, joins the dedicated `voxcpm-tts-gpu` thread,
/// and reclaims all Metal buffers and residency sets inside `with_autoreleasepool`.
#[derive(Debug)]
pub struct LoadedVoxCpm {
    handle: TtsActorHandle,
    shutdown: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
    memory_bytes: u64,
    capabilities: Vec<ModelCapability>,
    has_lora: bool,
}

impl LoadedVoxCpm {
    /// Spawns a dedicated `voxcpm-tts-gpu` OS thread that loads `model_spec` onto `backend`.
    ///
    /// # Errors
    /// Returns [`RuntimeError::LoadFailed`] if loading or thread spawn fails.
    pub fn spawn_on(
        backend: Arc<tensa::DefaultBackend>,
        model_id: String,
        model_spec: String,
        lora_path: Option<PathBuf>,
        estimated_floor_bytes: u64,
    ) -> RuntimeResult<Self> {
        let has_lora = lora_path.is_some();
        let (tx, mut rx) = mpsc::channel::<TtsCommand>(16);
        let (ready_tx, ready_rx) = oneshot::channel::<Result<(u64, u32), String>>();
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_bg = Arc::clone(&shutdown);

        let join = thread::Builder::new()
            .name("voxcpm-tts-gpu".to_owned())
            .spawn(move || {
                let model =
                    match VoxCpm2Model::from_pretrained_on(Arc::clone(&backend), &model_spec) {
                        Ok(mut m) => {
                            if let Some(ref lora) = lora_path
                                && let Err(err) = m.load_lora(lora)
                            {
                                backend.with_autoreleasepool(|| drop(m));
                                let _ = ready_tx.send(Err(format!("failed to load LoRA: {err}")));
                                return;
                            }
                            let mem = m.residency_bytes().max(estimated_floor_bytes);
                            let sr = m.sample_rate();
                            if ready_tx.send(Ok((mem, sr))).is_err() {
                                backend.with_autoreleasepool(|| drop(m));
                                return;
                            }
                            m
                        }
                        Err(err) => {
                            let _ = ready_tx.send(Err(err.to_string()));
                            return;
                        }
                    };

                while !shutdown_bg.load(Ordering::Acquire) {
                    let Some(cmd) = rx.blocking_recv() else {
                        break;
                    };
                    match cmd {
                        TtsCommand::Shutdown => break,
                        TtsCommand::Synthesize { request, reply } => {
                            let res = model.synthesize(&request).map_err(|e| e.to_string());
                            let _ = reply.send(res);
                        }
                        TtsCommand::SynthesizeStream { request, stream_tx } => {
                            let res = model.synthesize_streaming(&request, |chunk| {
                                if shutdown_bg.load(Ordering::Acquire) {
                                    return false;
                                }
                                stream_tx.blocking_send(StreamEvent::Chunk(chunk)).is_ok()
                            });
                            match res {
                                Ok(stats) => {
                                    let _ = stream_tx.blocking_send(StreamEvent::Done(stats));
                                }
                                Err(err) => {
                                    let _ = stream_tx.blocking_send(StreamEvent::Error(err));
                                }
                            }
                        }
                    }
                }

                backend.with_autoreleasepool(|| {
                    drop(model);
                });
                tracing::info!(
                    allocated_mib = backend.current_allocated_bytes() / (1024 * 1024),
                    "voxcpm-tts-gpu actor shut down cleanly and reclaimed GPU memory"
                );
            })
            .map_err(|err| RuntimeError::LoadFailed {
                id: model_id.clone(),
                reason: format!("failed to spawn voxcpm-tts-gpu thread: {err}"),
            })?;

        let (memory_bytes, sample_rate) = ready_rx
            .blocking_recv()
            .map_err(|_| RuntimeError::LoadFailed {
                id: model_id.clone(),
                reason: "voxcpm-tts-gpu thread exited before readiness".to_owned(),
            })?
            .map_err(|reason| RuntimeError::LoadFailed {
                id: model_id.clone(),
                reason,
            })?;

        Ok(Self {
            handle: TtsActorHandle {
                tx,
                sample_rate,
                model_id,
            },
            shutdown,
            join: Some(join),
            memory_bytes,
            capabilities: vec![ModelCapability::Tts],
            has_lora,
        })
    }

    /// Clones the async [`TtsActorHandle`].
    #[must_use]
    pub fn handle(&self) -> TtsActorHandle {
        self.handle.clone()
    }
}

impl Drop for LoadedVoxCpm {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        let _ = self.handle.tx.try_send(TtsCommand::Shutdown);
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

impl LoadedModel for LoadedVoxCpm {
    fn memory_bytes(&self) -> u64 {
        self.memory_bytes
    }

    fn capabilities(&self) -> &[ModelCapability] {
        &self.capabilities
    }

    fn runtime_metadata(&self) -> std::collections::BTreeMap<String, String> {
        let mut meta = std::collections::BTreeMap::new();
        meta.insert(
            "sample_rate".to_owned(),
            format!("{}Hz", self.handle.sample_rate),
        );
        if self.has_lora {
            meta.insert("lora".to_owned(), "mounted".to_owned());
        }
        meta
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// On-demand [`ModelLoader`] for VoxCPM2 sharing a single [`tensa::DefaultBackend`].
#[derive(Debug)]
pub struct VoxCpmLoader {
    backend: Arc<tensa::DefaultBackend>,
    model_spec: String,
    lora_path: Option<PathBuf>,
}

impl VoxCpmLoader {
    /// Creates a new on-demand VoxCPM2 loader sharing `backend`.
    #[must_use]
    pub const fn new(
        backend: Arc<tensa::DefaultBackend>,
        model_spec: String,
        lora_path: Option<PathBuf>,
    ) -> Self {
        Self {
            backend,
            model_spec,
            lora_path,
        }
    }
}

impl ModelLoader for VoxCpmLoader {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        let spec = desc
            .source_path
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| self.model_spec.clone());
        let loaded = LoadedVoxCpm::spawn_on(
            Arc::clone(&self.backend),
            desc.id.clone(),
            spec,
            self.lora_path.clone(),
            desc.estimated_bytes,
        )?;
        Ok(Box::new(loaded))
    }
}

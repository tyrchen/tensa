//! Dedicated `voxcpm-tts-gpu` OS worker thread, [`LoadedVoxCpm`], and [`VoxCpmLoader`].

use std::{
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::JoinHandle,
};

use tensa_core::Backend;
use tensa_runtime::{ModelCapability, Result as RuntimeResult};
use tensa_voxcpm::core::{GenerationStats, StreamEvent, SynthesisRequest, VoxCpm2Model};
use tokio::sync::{mpsc, oneshot};

use crate::media_common::{actor_rpc, define_model_loader, impl_loaded_model, spawn_gpu_actor};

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
        actor_rpc(
            &self.tx,
            "TTS",
            |reply| TtsCommand::Synthesize {
                request: Box::new(request),
                reply,
            },
            |e| e,
        )
        .await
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
    /// Returns [`tensa_runtime::RuntimeError::LoadFailed`] if loading or thread spawn fails.
    pub fn spawn_on(
        backend: Arc<tensa::DefaultBackend>,
        model_id: String,
        model_spec: String,
        lora_path: Option<PathBuf>,
        estimated_floor_bytes: u64,
    ) -> RuntimeResult<Self> {
        let has_lora = lora_path.is_some();
        let actor = spawn_gpu_actor(
            backend,
            &model_id,
            "voxcpm-tts-gpu",
            move |backend| {
                let mut m = VoxCpm2Model::from_pretrained_on(Arc::clone(backend), &model_spec)
                    .map_err(|e| e.to_string())?;
                if let Some(ref lora) = lora_path
                    && let Err(err) = m.load_lora(lora)
                {
                    backend.with_autoreleasepool(|| drop(m));
                    return Err(format!("failed to load LoRA: {err}"));
                }
                let mem = m.residency_bytes().max(estimated_floor_bytes);
                let sr = m.sample_rate();
                Ok((m, (mem, sr)))
            },
            |model, cmd, shutdown_bg| match cmd {
                TtsCommand::Shutdown => false,
                TtsCommand::Synthesize { request, reply } => {
                    let _ = reply.send(model.synthesize(&request).map_err(|e| e.to_string()));
                    true
                }
                TtsCommand::SynthesizeStream { request, stream_tx } => {
                    let res = model.synthesize_streaming(&request, |chunk| {
                        !shutdown_bg.load(Ordering::Acquire)
                            && stream_tx.blocking_send(StreamEvent::Chunk(chunk)).is_ok()
                    });
                    let _ = stream_tx.blocking_send(match res {
                        Ok(stats) => StreamEvent::Done(stats),
                        Err(err) => StreamEvent::Error(err),
                    });
                    true
                }
            },
        )?;
        let (memory_bytes, sample_rate) = actor.ready;

        Ok(Self {
            handle: TtsActorHandle {
                tx: actor.tx,
                sample_rate,
                model_id,
            },
            shutdown: actor.shutdown,
            join: Some(actor.join),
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

impl_loaded_model!(LoadedVoxCpm, |s| {
    let mut meta = std::collections::BTreeMap::from([(
        "sample_rate".to_owned(),
        format!("{}Hz", s.handle.sample_rate),
    )]);
    if s.has_lora {
        meta.insert("lora".to_owned(), "mounted".to_owned());
    }
    meta
});

define_model_loader! {
    /// On-demand [`tensa_runtime::ModelLoader`] for VoxCPM2 sharing a single [`tensa::DefaultBackend`].
    pub struct VoxCpmLoader {
        backend: Arc<tensa::DefaultBackend>,
        model_spec: String,
        lora_path: Option<PathBuf>,
    }
    load(this, desc) => {
        let spec = desc
            .source_path
            .as_ref()
            .map_or_else(|| this.model_spec.clone(), |p| p.display().to_string());
        LoadedVoxCpm::spawn_on(
            Arc::clone(&this.backend),
            desc.id.clone(),
            spec,
            this.lora_path.clone(),
            desc.estimated_bytes,
        )
    }
}

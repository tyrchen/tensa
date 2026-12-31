//! Resident GPU model wrappers, on-demand loaders, and [`TalkerStream`] adapters for
//! Fish Audio Realtime1-Mini (`ATD` + `Thinker` + `VoxCPM2` / `CosyVoice3`).

use std::{
    any::Any,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use tensa_fish_realtime::{
    atd::FishAtdModel,
    duplex::{TalkerAudioChunk, TalkerStream, decimate_48k_to_24k, resample_linear},
    thinker::FishThinkerModel,
};
use tensa_runtime::{
    LoadedModel, ModelCapability, ModelDescriptor, ModelLoader, Result as RuntimeResult,
    RuntimeError,
};
use tensa_voxcpm::core::{StreamEvent, SynthesisRequest};
use tokio::sync::mpsc;
use tracing::warn;

use crate::tts::TtsActorHandle;

/// Resident GPU-loaded `FishAtdModel` inside [`tensa_runtime::ModelManager`].
#[derive(Debug)]
pub struct LoadedFishAtd {
    model: Arc<FishAtdModel<tensa::DefaultBackend>>,
    capabilities: Vec<ModelCapability>,
}

impl LoadedFishAtd {
    /// Returns a cloned handle to the underlying GPU-resident ATD model.
    #[must_use]
    pub fn model(&self) -> Arc<FishAtdModel<tensa::DefaultBackend>> {
        Arc::clone(&self.model)
    }
}

impl LoadedModel for LoadedFishAtd {
    fn memory_bytes(&self) -> u64 {
        self.model.memory_bytes() as u64
    }

    fn capabilities(&self) -> &[ModelCapability] {
        &self.capabilities
    }

    fn runtime_metadata(&self) -> std::collections::BTreeMap<String, String> {
        std::collections::BTreeMap::from([("role".to_owned(), "turn-detector".to_owned())])
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// On-demand [`ModelLoader`] for `fishaudio/realtime1-mini-atd`.
#[derive(Debug)]
pub struct FishAtdLoader {
    backend: Arc<tensa::DefaultBackend>,
    model_dir: PathBuf,
}

impl FishAtdLoader {
    /// Creates a new ATD loader pointing at `model_dir`.
    #[must_use]
    pub fn new(backend: Arc<tensa::DefaultBackend>, model_dir: PathBuf) -> Self {
        Self { backend, model_dir }
    }
}

impl ModelLoader for FishAtdLoader {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        let model =
            FishAtdModel::load(Arc::clone(&self.backend), &self.model_dir).map_err(|e| {
                RuntimeError::LoadFailed {
                    id: desc.id.clone(),
                    reason: e.to_string(),
                }
            })?;
        Ok(Box::new(LoadedFishAtd {
            model: Arc::new(model),
            capabilities: desc.capabilities.clone(),
        }))
    }
}

/// Resident GPU-loaded `FishThinkerModel` inside [`tensa_runtime::ModelManager`].
#[derive(Debug)]
pub struct LoadedFishThinker {
    model: Arc<FishThinkerModel<tensa::DefaultBackend>>,
    capabilities: Vec<ModelCapability>,
}

impl LoadedFishThinker {
    /// Returns a cloned handle to the underlying GPU-resident Thinker model.
    #[must_use]
    pub fn model(&self) -> Arc<FishThinkerModel<tensa::DefaultBackend>> {
        Arc::clone(&self.model)
    }
}

impl LoadedModel for LoadedFishThinker {
    fn memory_bytes(&self) -> u64 {
        self.model.memory_bytes() as u64
    }

    fn capabilities(&self) -> &[ModelCapability] {
        &self.capabilities
    }

    fn runtime_metadata(&self) -> std::collections::BTreeMap<String, String> {
        std::collections::BTreeMap::from([("role".to_owned(), "thinker".to_owned())])
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// On-demand [`ModelLoader`] for `fishaudio/realtime1-mini-thinker`.
#[derive(Debug)]
pub struct FishThinkerLoader {
    backend: Arc<tensa::DefaultBackend>,
    model_dir: PathBuf,
}

impl FishThinkerLoader {
    /// Creates a new Thinker loader pointing at `model_dir`.
    #[must_use]
    pub fn new(backend: Arc<tensa::DefaultBackend>, model_dir: PathBuf) -> Self {
        Self { backend, model_dir }
    }
}

impl ModelLoader for FishThinkerLoader {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        let model =
            FishThinkerModel::load(Arc::clone(&self.backend), &self.model_dir).map_err(|e| {
                RuntimeError::LoadFailed {
                    id: desc.id.clone(),
                    reason: e.to_string(),
                }
            })?;
        Ok(Box::new(LoadedFishThinker {
            model: Arc::new(model),
            capabilities: desc.capabilities.clone(),
        }))
    }
}

/// [`TalkerStream`] adapter driving `tensa`'s resident `VoxCPM2` streaming GPU actor
/// (`48 kHz -> 24 kHz` FIR decimation + cooperative barge-in cancellation).
#[derive(Debug, Clone)]
pub struct VoxCpmTalker {
    handle: TtsActorHandle,
}

impl VoxCpmTalker {
    /// Wraps an active [`TtsActorHandle`] from [`crate::tts::LoadedVoxCpm`].
    #[must_use]
    pub const fn new(handle: TtsActorHandle) -> Self {
        Self { handle }
    }
}

impl TalkerStream for VoxCpmTalker {
    fn synthesize_sentence(
        &self,
        generation_id: u64,
        sentence: String,
        _voice: Option<String>,
        cancel: Arc<AtomicBool>,
        tx: mpsc::Sender<TalkerAudioChunk>,
    ) {
        let handle = self.handle.clone();
        tokio::spawn(async move {
            if cancel.load(Ordering::Acquire) {
                return;
            }
            let req = SynthesisRequest::builder().text(sentence.clone()).build();
            let Ok(mut stream_rx) = handle.synthesize_stream(req).await else {
                return;
            };
            let mut first = true;
            while let Some(ev) = stream_rx.recv().await {
                if cancel.load(Ordering::Acquire) {
                    drop(stream_rx);
                    return;
                }
                match ev {
                    StreamEvent::Chunk(chunk) => {
                        let pcm_24k = if chunk.sample_rate == 48_000 {
                            decimate_48k_to_24k(&chunk.samples)
                        } else {
                            resample_linear(&chunk.samples, chunk.sample_rate as usize, 24_000)
                        };
                        let msg = TalkerAudioChunk {
                            generation_id,
                            sentence_text: if first { Some(sentence.clone()) } else { None },
                            pcm_24k,
                            is_sentence_end: false,
                        };
                        first = false;
                        if tx.send(msg).await.is_err() {
                            return;
                        }
                    }
                    StreamEvent::Done(_) => {
                        let _ = tx
                            .send(TalkerAudioChunk {
                                generation_id,
                                sentence_text: if first { Some(sentence.clone()) } else { None },
                                pcm_24k: Vec::new(),
                                is_sentence_end: true,
                            })
                            .await;
                        return;
                    }
                    StreamEvent::Error(err) => {
                        warn!(error = %err, "VoxCPM2 streaming synthesis failed during realtime turn");
                        return;
                    }
                }
            }
        });
    }
}

/// [`TalkerStream`] adapter driving `tensa`'s resident Fun-CosyVoice 3.0 GPU actor at its native
/// `24 kHz` sample rate (zero `48 kHz -> 24 kHz` decimation, cooperative barge-in cancellation;
/// `clade:DES-526` §7.2).
#[cfg(feature = "cosyvoice3")]
#[derive(Debug, Clone)]
pub struct CosyVoice3Talker {
    handle: crate::cosyvoice3::CosyVoice3ActorHandle,
}

#[cfg(feature = "cosyvoice3")]
impl CosyVoice3Talker {
    /// Wraps an active [`crate::cosyvoice3::CosyVoice3ActorHandle`] from
    /// [`crate::cosyvoice3::LoadedCosyVoice3`].
    #[must_use]
    pub const fn new(handle: crate::cosyvoice3::CosyVoice3ActorHandle) -> Self {
        Self { handle }
    }
}

#[cfg(feature = "cosyvoice3")]
impl TalkerStream for CosyVoice3Talker {
    fn synthesize_sentence(
        &self,
        generation_id: u64,
        sentence: String,
        voice: Option<String>,
        cancel: Arc<AtomicBool>,
        tx: mpsc::Sender<TalkerAudioChunk>,
    ) {
        let handle = self.handle.clone();
        tokio::spawn(async move {
            if cancel.load(Ordering::Acquire) {
                return;
            }
            let requested_voice = voice
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
            let (voice_id, ref_audio_bytes, prompt_text) = if let Some(vid) = requested_voice {
                match crate::cosyvoice3::load_voice_store_fallback(&vid).await {
                    Some((wav, pt)) => (Some(vid), Some(wav), pt),
                    None => (Some(vid), None, None),
                }
            } else if let Some((vid, wav, pt)) =
                crate::cosyvoice3::load_default_voice_fallback().await
            {
                (Some(vid), wav, pt)
            } else {
                warn!(
                    "CosyVoice3 realtime talker has no voice selected and no saved default voice \
                     (save a voice via POST /v1/audio/voices or set \
                     TENSA_COSYVOICE3_DEFAULT_VOICE)"
                );
                let _ = tx
                    .send(TalkerAudioChunk {
                        generation_id,
                        sentence_text: Some(sentence),
                        pcm_24k: Vec::new(),
                        is_sentence_end: true,
                    })
                    .await;
                return;
            };
            let req = tensa_cosyvoice3::SynthesisRequest {
                text: sentence.clone(),
                voice_id,
                ref_audio_bytes,
                prompt_text,
                instruct: None,
                sampling: None,
                seed: 1986,
            };
            let Ok(mut stream_rx) = handle.synthesize_stream(req, Arc::clone(&cancel)).await else {
                return;
            };
            let mut first = true;
            while let Some(ev) = stream_rx.recv().await {
                if cancel.load(Ordering::Acquire) {
                    drop(stream_rx);
                    return;
                }
                match ev {
                    tensa_cosyvoice3::StreamEvent::Chunk(chunk) => {
                        let pcm_24k = if chunk.sample_rate == 24_000 {
                            chunk.samples
                        } else {
                            resample_linear(&chunk.samples, chunk.sample_rate as usize, 24_000)
                        };
                        let msg = TalkerAudioChunk {
                            generation_id,
                            sentence_text: if first { Some(sentence.clone()) } else { None },
                            pcm_24k,
                            is_sentence_end: false,
                        };
                        first = false;
                        if tx.send(msg).await.is_err() {
                            return;
                        }
                    }
                    tensa_cosyvoice3::StreamEvent::Done(_) => {
                        let _ = tx
                            .send(TalkerAudioChunk {
                                generation_id,
                                sentence_text: if first { Some(sentence.clone()) } else { None },
                                pcm_24k: Vec::new(),
                                is_sentence_end: true,
                            })
                            .await;
                        return;
                    }
                    tensa_cosyvoice3::StreamEvent::Error(err) => {
                        warn!(
                            error = %err,
                            "CosyVoice3 streaming synthesis failed during realtime turn"
                        );
                        return;
                    }
                    _ => {}
                }
            }
        });
    }
}

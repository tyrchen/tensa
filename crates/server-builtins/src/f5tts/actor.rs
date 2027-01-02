//! Dedicated `f5-tts-gpu` synthesis actor, hot-swappable LoRA loader, and [`ModelLoader`].

use std::{
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};

use tensa_audio_train::Vocos24k;
use tensa_core::Backend;
use tensa_f5_tts::{
    F5Config, F5DiT, F5Tokenizer, F5VoiceStore, LoraConfig, SampleOptions, TARGET_SR,
    chunk_f5_text, compute_total_duration, concat_with_crossfade, normalize_ref_text,
    synthesize_f5_clip_with_options, vocos_mel_f5,
};
use tensa_runtime::{
    LoadedModel, ModelCapability, ModelDescriptor, ModelLoader, Result as RuntimeResult,
    RuntimeError,
};
use tensa_tensor::{Device, Tensor};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc, oneshot};

use super::discovery::{LoraCacheKey, LoraSource, resolve_f5_checkpoint_files, resolve_vocos_file};
use crate::media_common::{
    actor_rpc, impl_loaded_model, send_stream_event_bounded as common_send_stream_event_bounded,
    spawn_gpu_actor,
};

const MAX_INFLIGHT_F5_JOBS: usize = 4;
pub(super) const MAX_F5_CHUNKS_PER_REQUEST: usize = 32;
const MAX_F5_TOTAL_GEN_FRAMES: usize = 16_384;
const F5_STREAM_SEND_TIMEOUT: Duration = Duration::from_secs(30);
const F5_STREAM_TERMINAL_SEND_TIMEOUT: Duration = Duration::from_secs(2);

pub(super) fn validate_chunk_budget(
    chunks: &[String],
    ref_frames: usize,
    ref_text_clean: &str,
    speed: f32,
) -> Result<(), String> {
    if chunks.is_empty() {
        return Err("target text produced zero synthesis chunks".to_owned());
    }
    if chunks.len() > MAX_F5_CHUNKS_PER_REQUEST {
        return Err(format!(
            "input splits into {} chunks, exceeding maximum allowed \
             ({MAX_F5_CHUNKS_PER_REQUEST}); shorten input text or increase `chunkMaxUnits`",
            chunks.len()
        ));
    }
    let mut total_gen_frames = 0usize;
    for seg in chunks {
        let total = compute_total_duration(ref_frames, ref_text_clean, seg, speed);
        total_gen_frames = total_gen_frames.saturating_add(total.saturating_sub(ref_frames));
        if total_gen_frames > MAX_F5_TOTAL_GEN_FRAMES {
            return Err(format!(
                "estimated cumulative synthesis length exceeds maximum allowed \
                 ({MAX_F5_TOTAL_GEN_FRAMES} frames, ~174s); shorten the input text or reference \
                 audio"
            ));
        }
    }
    Ok(())
}

pub(super) fn send_stream_event_bounded(
    stream_tx: &mpsc::Sender<F5StreamEvent>,
    event: F5StreamEvent,
    shutdown: &AtomicBool,
    timeout: Duration,
) -> bool {
    common_send_stream_event_bounded(stream_tx, event, None, shutdown, timeout)
}

pub(super) struct F5SynthJob {
    pub(super) text: String,
    pub(super) ref_wav_24k: Vec<f32>,
    pub(super) ref_hash: u64,
    pub(super) ref_text: String,
    pub(super) lora: Option<LoraSource>,
    pub(super) steps: usize,
    pub(super) use_epss: bool,
    pub(super) cfg: f32,
    pub(super) cfg_skip_tail: usize,
    pub(super) tea_cache_thresh: f32,
    pub(super) sway: f32,
    pub(super) speed: f32,
    pub(super) auto_chunk: bool,
    pub(super) chunk_max_units: usize,
    pub(super) seed: u64,
    pub(super) _admission: Option<OwnedSemaphorePermit>,
}

/// Statistics returned from one F5-TTS synthesis call.
#[derive(Debug, Clone)]
pub struct F5SynthStats {
    /// Output sample rate in Hz (`24000`).
    pub sample_rate: u32,
    /// Synthesized audio duration in seconds.
    pub duration_secs: f32,
    /// Total wall-clock elapsed duration in milliseconds.
    pub elapsed_ms: u64,
    /// Real-time factor (`elapsed / duration`; `< 1.0` is faster than real time).
    pub rtf: f32,
    /// Effective ODE steps executed per chunk.
    pub steps: usize,
    /// Number of sentence chunks synthesized.
    pub chunks: usize,
    /// Whether a LoRA adapter was active for this clip.
    pub has_lora: bool,
}

/// Incremental streaming event emitted by the F5-TTS GPU worker thread.
#[derive(Debug)]
pub enum F5StreamEvent {
    /// One completed 24 kHz mono `f32` PCM sentence chunk ready for immediate playback.
    Chunk(Vec<f32>),
    /// End-of-stream marker.
    Done,
    /// Terminal synthesis error.
    Error(String),
}

enum F5Command {
    Synthesize {
        job: Box<F5SynthJob>,
        reply: oneshot::Sender<Result<(Vec<f32>, F5SynthStats), String>>,
    },
    SynthesizeStream {
        job: Box<F5SynthJob>,
        stream_tx: mpsc::Sender<F5StreamEvent>,
    },
    Shutdown,
}

/// Cloneable async handle to an active F5-TTS GPU worker thread.
#[derive(Debug, Clone)]
pub struct F5TtsActorHandle {
    tx: mpsc::Sender<F5Command>,
    admission: Arc<Semaphore>,
    voices_dir: PathBuf,
    default_lora: Option<(PathBuf, usize, f32)>,
}

impl F5TtsActorHandle {
    /// Configured F5-TTS voice library directory.
    #[must_use]
    pub fn voices_dir(&self) -> &Path {
        &self.voices_dir
    }

    /// Optional default startup LoRA `(path, rank, alpha)`.
    #[must_use]
    pub fn default_lora(&self) -> Option<&(PathBuf, usize, f32)> {
        self.default_lora.as_ref()
    }

    pub(super) async fn acquire_admission(&self) -> Result<OwnedSemaphorePermit, String> {
        Arc::clone(&self.admission)
            .acquire_owned()
            .await
            .map_err(|_| "F5-TTS GPU worker stopped".to_owned())
    }

    pub(super) async fn synthesize(
        &self,
        job: F5SynthJob,
    ) -> Result<(Vec<f32>, F5SynthStats), String> {
        actor_rpc(
            &self.tx,
            "F5-TTS",
            |reply| F5Command::Synthesize {
                job: Box::new(job),
                reply,
            },
            |e| e,
        )
        .await
    }

    pub(super) async fn synthesize_stream(
        &self,
        job: F5SynthJob,
    ) -> Result<mpsc::Receiver<F5StreamEvent>, String> {
        let (stream_tx, stream_rx) = mpsc::channel(8);
        self.tx
            .send(F5Command::SynthesizeStream {
                job: Box::new(job),
                stream_tx,
            })
            .await
            .map_err(|_| "F5-TTS GPU worker stopped".to_owned())?;
        Ok(stream_rx)
    }
}

struct F5WorkerState {
    dev: Device<tensa::DefaultBackend>,
    tok: F5Tokenizer,
    vocos: Vocos24k<tensa::DefaultBackend>,
    model_file: PathBuf,
    model: Option<F5DiT<tensa::DefaultBackend>>,
    active_lora_key: Option<LoraCacheKey>,
    cached_ref: Option<(u64, Tensor<tensa::DefaultBackend>)>,
}

impl F5WorkerState {
    fn load_dit(&self, lora: Option<&LoraSource>) -> Result<F5DiT<tensa::DefaultBackend>, String> {
        let f5_cfg = F5Config {
            text_num_embeds: self.tok.vocab_size(),
            ..F5Config::default()
        };
        let lora_cfg = lora.map_or_else(LoraConfig::default, |src| LoraConfig {
            rank: src.rank(),
            alpha: src.alpha(),
        });
        let mut m = F5DiT::load_hf(&self.dev, &self.model_file, f5_cfg, lora_cfg)
            .map_err(|e| format!("F5DiT load failed: {e}"))?;
        if let Some(src) = lora {
            match src {
                LoraSource::File { path, .. } => m
                    .load_lora(&self.dev, path)
                    .map_err(|e| format!("F5 LoRA load failed: {e}"))?,
                LoraSource::Bytes { bytes, .. } => m
                    .load_lora_bytes(&self.dev, bytes)
                    .map_err(|e| format!("F5 LoRA load failed: {e}"))?,
            }
        }
        m.prepare_for_inference(true)
            .map_err(|e| format!("F5 BF16 prepare failed: {e}"))?;
        Ok(m)
    }

    fn run_chunks(
        &mut self,
        job: &F5SynthJob,
        shutdown: Option<&AtomicBool>,
        mut on_chunk: impl FnMut(Vec<f32>, usize) -> bool,
    ) -> Result<(usize, usize), String> {
        let desired_key = job.lora.as_ref().map(LoraSource::cache_key);
        if self.model.is_none() || desired_key != self.active_lora_key {
            self.model = None;
            self.active_lora_key = None;
            self.model = Some(self.load_dit(job.lora.as_ref())?);
            self.active_lora_key = desired_key;
        }
        let active_model = self
            .model
            .as_ref()
            .ok_or_else(|| "F5-TTS model is not loaded".to_owned())?;

        let ref_mel = match &self.cached_ref {
            Some((h, t)) if *h == job.ref_hash => t.clone(),
            _ => {
                let ref_t =
                    Tensor::from_slice_f32(&self.dev, &job.ref_wav_24k, [1, job.ref_wav_24k.len()])
                        .map_err(|e| e.to_string())?;
                let mel = vocos_mel_f5(&self.vocos, &ref_t).map_err(|e| e.to_string())?;
                self.cached_ref = Some((job.ref_hash, mel.clone()));
                mel
            }
        };

        let ref_text_clean = normalize_ref_text(&job.ref_text);
        let chunks_text = if job.auto_chunk {
            chunk_f5_text(&job.text, job.chunk_max_units)
        } else {
            vec![job.text.clone()]
        };
        validate_chunk_budget(&chunks_text, ref_mel.dims()[1], &ref_text_clean, job.speed)?;
        let opts = SampleOptions {
            use_epss: job.use_epss,
            cfg_skip_tail: job.cfg_skip_tail,
            tea_cache_thresh: job.tea_cache_thresh,
        };
        let mut effective_steps = job.steps;
        let total_chunks = chunks_text.len();
        for (ci, seg) in chunks_text.iter().enumerate() {
            if shutdown.is_some_and(|s| s.load(Ordering::Acquire)) {
                break;
            }
            let (wav, _frames, prof, _vocos_ms) = synthesize_f5_clip_with_options(
                &self.dev,
                active_model,
                &self.vocos,
                &self.tok,
                &ref_mel,
                &ref_text_clean,
                seg,
                job.steps,
                job.cfg,
                job.sway,
                job.speed,
                opts,
                job.seed.wrapping_add(ci as u64),
            )
            .map_err(|e| e.to_string())?;
            effective_steps = prof.steps;
            if !on_chunk(wav, total_chunks) {
                break;
            }
        }
        Ok((effective_steps, total_chunks))
    }
}

fn apply_edge_fade(samples: &mut [f32]) {
    let fade = 144usize.min(samples.len() / 4); // 6 ms anti-click ramp
    if fade > 0 {
        let denom = fade as f32;
        for (i, s) in samples[..fade].iter_mut().enumerate() {
            *s *= (i as f32) / denom;
        }
        let start = samples.len() - fade;
        for (i, s) in samples[start..].iter_mut().enumerate() {
            *s *= 1.0 - (i as f32) / denom;
        }
    }
}

/// Resident F5-TTS v1 Base + Vocos24k synthesis engine registered inside
/// [`tensa_runtime::ModelManager`].
#[derive(Debug)]
pub struct LoadedF5Tts {
    handle: F5TtsActorHandle,
    shutdown: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
    memory_bytes: u64,
    capabilities: Vec<ModelCapability>,
}

impl LoadedF5Tts {
    /// Spawns a dedicated `f5-tts-gpu` OS thread sharing `backend` with BF16 NAX weights.
    ///
    /// # Errors
    /// Returns [`RuntimeError::LoadFailed`] if checkpoints are missing or GPU load fails.
    #[allow(clippy::too_many_arguments)]
    pub fn spawn_on(
        backend: Arc<tensa::DefaultBackend>,
        model_id: String,
        model_dir: PathBuf,
        vocos_path: Option<PathBuf>,
        default_lora: Option<(PathBuf, usize, f32)>,
        voices_dir: PathBuf,
        estimated_floor_bytes: u64,
    ) -> RuntimeResult<Self> {
        let (model_file, vocab_file) =
            resolve_f5_checkpoint_files(&model_dir).ok_or_else(|| RuntimeError::LoadFailed {
                id: model_id.clone(),
                reason: format!(
                    "F5-TTS checkpoint directory {} is missing model_1250000.safetensors or \
                     vocab.txt",
                    model_dir.display()
                ),
            })?;
        let vocos_file =
            resolve_vocos_file(vocos_path.as_deref()).ok_or_else(|| RuntimeError::LoadFailed {
                id: model_id.clone(),
                reason: "missing companion Vocos24k vocoder (charactr/vocos-mel-24khz)".to_owned(),
            })?;

        let init_lora = default_lora.clone();
        let backend_run = Arc::clone(&backend);
        let actor = spawn_gpu_actor(
            backend,
            &model_id,
            "f5-tts-gpu",
            move |backend| {
                let before = backend.current_allocated_bytes() as u64;
                let dev = Device::new(Arc::clone(backend))
                    .map_err(|e| format!("device init failed: {e}"))?;
                let tok = F5Tokenizer::load(&vocab_file)
                    .map_err(|e| format!("vocab load failed: {e}"))?;
                let vocos = Vocos24k::load_auto(&dev, &vocos_file)
                    .map_err(|e| format!("Vocos24k load failed: {e}"))?;
                let init_lora_src =
                    init_lora.map(|(path, rank, alpha)| LoraSource::File { path, rank, alpha });
                let mut worker = F5WorkerState {
                    dev,
                    tok,
                    vocos,
                    model_file,
                    model: None,
                    active_lora_key: init_lora_src.as_ref().map(LoraSource::cache_key),
                    cached_ref: None,
                };
                if let Some(ref src) = init_lora_src {
                    worker.model = Some(worker.load_dit(Some(src))?);
                }
                let mem = (backend.current_allocated_bytes() as u64)
                    .saturating_sub(before)
                    .max(estimated_floor_bytes);
                Ok((worker, mem))
            },
            move |worker, cmd, shutdown_bg| match cmd {
                F5Command::Shutdown => false,
                F5Command::Synthesize { job, reply } => {
                    let res = backend_run.with_autoreleasepool(|| {
                        let t0 = Instant::now();
                        let mut chunk_wavs = Vec::new();
                        let (steps, chunks) = worker.run_chunks(&job, None, |wav, _| {
                            chunk_wavs.push(wav);
                            true
                        })?;
                        let wav = concat_with_crossfade(&chunk_wavs, 288);
                        let elapsed = t0.elapsed();
                        let duration_secs = wav.len() as f32 / TARGET_SR as f32;
                        Ok((
                            wav,
                            F5SynthStats {
                                sample_rate: TARGET_SR,
                                duration_secs,
                                elapsed_ms: u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX),
                                rtf: elapsed.as_secs_f32() / duration_secs.max(1e-3),
                                steps,
                                chunks,
                                has_lora: job.lora.is_some(),
                            },
                        ))
                    });
                    let _ = reply.send(res);
                    true
                }
                F5Command::SynthesizeStream { job, stream_tx } => {
                    let res = backend_run.with_autoreleasepool(|| {
                        let t0 = Instant::now();
                        let mut total_samples = 0usize;
                        let (steps, chunks) =
                            worker.run_chunks(&job, Some(shutdown_bg), |mut wav, total| {
                                if total > 1 {
                                    apply_edge_fade(&mut wav);
                                }
                                total_samples += wav.len();
                                send_stream_event_bounded(
                                    &stream_tx,
                                    F5StreamEvent::Chunk(wav),
                                    shutdown_bg,
                                    F5_STREAM_SEND_TIMEOUT,
                                )
                            })?;
                        let elapsed = t0.elapsed();
                        let duration_secs = total_samples as f32 / TARGET_SR as f32;
                        tracing::debug!(
                            duration_secs,
                            elapsed_ms = u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX),
                            rtf = elapsed.as_secs_f32() / duration_secs.max(1e-3),
                            steps,
                            chunks,
                            has_lora = job.lora.is_some(),
                            "f5-tts streaming synthesis completed"
                        );
                        Ok(())
                    });
                    let evt = match res {
                        Ok(()) => F5StreamEvent::Done,
                        Err(err) => F5StreamEvent::Error(err),
                    };
                    let _ = send_stream_event_bounded(
                        &stream_tx,
                        evt,
                        shutdown_bg,
                        F5_STREAM_TERMINAL_SEND_TIMEOUT,
                    );
                    true
                }
            },
        )?;

        Ok(Self {
            handle: F5TtsActorHandle {
                tx: actor.tx,
                admission: Arc::new(Semaphore::new(MAX_INFLIGHT_F5_JOBS)),
                voices_dir,
                default_lora,
            },
            shutdown: actor.shutdown,
            join: Some(actor.join),
            memory_bytes: actor.ready,
            capabilities: vec![ModelCapability::Tts],
        })
    }

    /// Clones the async [`F5TtsActorHandle`].
    #[must_use]
    pub fn handle(&self) -> F5TtsActorHandle {
        self.handle.clone()
    }
}

impl Drop for LoadedF5Tts {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        self.handle.admission.close();
        let _ = self.handle.tx.try_send(F5Command::Shutdown);
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

impl_loaded_model!(LoadedF5Tts, |s| {
    let mut meta =
        std::collections::BTreeMap::from([("sample_rate".to_owned(), format!("{TARGET_SR}Hz"))]);
    if s.handle.default_lora.is_some() {
        meta.insert("lora".to_owned(), "mounted".to_owned());
    }
    meta
});

/// On-demand [`ModelLoader`] for F5-TTS v1 Base + Vocos24k sharing a single
/// [`tensa::DefaultBackend`].
#[derive(Debug)]
pub struct F5TtsLoader {
    backend: Arc<tensa::DefaultBackend>,
    model_dir: PathBuf,
    vocos_path: Option<PathBuf>,
    default_lora: Option<(PathBuf, usize, f32)>,
    voices_dir: PathBuf,
}

impl F5TtsLoader {
    /// Creates a new on-demand F5-TTS loader sharing `backend`.
    #[must_use]
    pub fn new(
        backend: Arc<tensa::DefaultBackend>,
        model_dir: PathBuf,
        vocos_path: Option<PathBuf>,
        default_lora: Option<(PathBuf, usize, f32)>,
        voices_dir: Option<PathBuf>,
    ) -> Self {
        Self {
            backend,
            model_dir,
            vocos_path,
            default_lora,
            voices_dir: voices_dir.unwrap_or_else(F5VoiceStore::default_dir),
        }
    }
}

impl ModelLoader for F5TtsLoader {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        let dir = desc
            .source_path
            .clone()
            .unwrap_or_else(|| self.model_dir.clone());
        let loaded = LoadedF5Tts::spawn_on(
            Arc::clone(&self.backend),
            desc.id.clone(),
            dir,
            self.vocos_path.clone(),
            self.default_lora.clone(),
            self.voices_dir.clone(),
            desc.estimated_bytes,
        )?;
        Ok(Box::new(loaded))
    }
}

//! Dedicated `f5-tts-gpu` synthesis actor, hot-swappable LoRA loader, and [`ModelLoader`].

use std::{
    any::Any,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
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

use super::discovery::{LoraSource, resolve_f5_checkpoint_files, resolve_vocos_file};

/// Maximum number of concurrent in-flight F5-TTS synthesis jobs allowed to hold loaded voice
/// snapshots (up to 128 MiB LoRA bytes each) in host memory at once.
const MAX_INFLIGHT_F5_JOBS: usize = 4;

/// Maximum number of auto-chunked sentences permitted in a single F5-TTS synthesis request.
pub(super) const MAX_F5_CHUNKS_PER_REQUEST: usize = 32;

/// Maximum cumulative generated Log-Mel frames across all chunks in a single F5-TTS request
/// (`16_384` frames ~= 174 s at 24 kHz / hop 256, ~16 MiB f32 PCM), bounding both host memory
/// and single-request GPU actor occupancy.
const MAX_F5_TOTAL_GEN_FRAMES: usize = 16_384;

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
        let gen_frames = total.saturating_sub(ref_frames);
        total_gen_frames = total_gen_frames.saturating_add(gen_frames);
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

/// Maximum time the shared GPU worker waits on a full streaming channel before abandoning a
/// stalled client so other synthesis requests are never blocked indefinitely.
const F5_STREAM_SEND_TIMEOUT: Duration = Duration::from_secs(30);

/// Maximum wait for terminal (`Done` / `Error`) streaming events.
const F5_STREAM_TERMINAL_SEND_TIMEOUT: Duration = Duration::from_secs(2);

pub(super) fn send_stream_event_bounded(
    stream_tx: &mpsc::Sender<F5StreamEvent>,
    mut event: F5StreamEvent,
    shutdown: &AtomicBool,
    timeout: Duration,
) -> bool {
    let deadline = Instant::now() + timeout;
    loop {
        match stream_tx.try_send(event) {
            Ok(()) => return true,
            Err(mpsc::error::TrySendError::Closed(_)) => return false,
            Err(mpsc::error::TrySendError::Full(returned)) => {
                if shutdown.load(Ordering::Acquire) || Instant::now() >= deadline {
                    return false;
                }
                event = returned;
                thread::sleep(Duration::from_millis(5));
            }
        }
    }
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
    /// Bounded admission permit acquired before loading voice/LoRA bytes and held until synthesis
    /// completes or is cancelled.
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
        let (tx, rx) = oneshot::channel();
        self.tx
            .send(F5Command::Synthesize {
                job: Box::new(job),
                reply: tx,
            })
            .await
            .map_err(|_| "F5-TTS GPU worker stopped".to_owned())?;
        rx.await
            .map_err(|_| "F5-TTS GPU worker dropped reply".to_owned())?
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

        let (tx, mut rx) = mpsc::channel::<F5Command>(16);
        let (ready_tx, ready_rx) = oneshot::channel::<Result<u64, String>>();
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_bg = Arc::clone(&shutdown);
        let init_lora = default_lora.clone();

        let join = thread::Builder::new()
            .name("f5-tts-gpu".to_owned())
            .spawn(move || {
                let before = backend.current_allocated_bytes() as u64;
                let dev = match Device::new(Arc::clone(&backend)) {
                    Ok(d) => d,
                    Err(err) => {
                        let _ = ready_tx.send(Err(format!("device init failed: {err}")));
                        return;
                    }
                };
                let tok = match F5Tokenizer::load(&vocab_file) {
                    Ok(t) => t,
                    Err(err) => {
                        let _ = ready_tx.send(Err(format!("vocab load failed: {err}")));
                        return;
                    }
                };
                let vocos = match Vocos24k::load_auto(&dev, &vocos_file) {
                    Ok(v) => v,
                    Err(err) => {
                        let _ = ready_tx.send(Err(format!("Vocos24k load failed: {err}")));
                        return;
                    }
                };

                let load_model =
                    |lora: Option<&LoraSource>| -> Result<F5DiT<tensa::DefaultBackend>, String> {
                        let f5_cfg = F5Config {
                            text_num_embeds: tok.vocab_size(),
                            ..F5Config::default()
                        };
                        let lora_cfg = lora.map_or_else(LoraConfig::default, |src| LoraConfig {
                            rank: src.rank(),
                            alpha: src.alpha(),
                        });
                        let mut m = F5DiT::load_hf(&dev, &model_file, f5_cfg, lora_cfg)
                            .map_err(|e| format!("F5DiT load failed: {e}"))?;
                        if let Some(src) = lora {
                            match src {
                                LoraSource::File { path, .. } => m
                                    .load_lora(&dev, path)
                                    .map_err(|e| format!("F5 LoRA load failed: {e}"))?,
                                LoraSource::Bytes { bytes, .. } => {
                                    m.load_lora_bytes(&dev, bytes)
                                        .map_err(|e| format!("F5 LoRA load failed: {e}"))?
                                }
                            }
                        }
                        m.prepare_for_inference(true)
                            .map_err(|e| format!("F5 BF16 prepare failed: {e}"))?;
                        Ok(m)
                    };

                // Lazy-load `F5DiT` on the first synthesis request unless an explicit startup LoRA
                // was configured, avoiding a 4-5s double-load when the first request selects a
                // LoRA voice profile from the voice store.
                let init_lora_src =
                    init_lora.map(|(path, rank, alpha)| LoraSource::File { path, rank, alpha });
                let mut active_lora_key = init_lora_src.as_ref().map(LoraSource::cache_key);
                let mut model: Option<F5DiT<tensa::DefaultBackend>> =
                    if let Some(ref src) = init_lora_src {
                        match load_model(Some(src)) {
                            Ok(m) => Some(m),
                            Err(err) => {
                                let _ = ready_tx.send(Err(err));
                                return;
                            }
                        }
                    } else {
                        None
                    };
                let after = backend.current_allocated_bytes() as u64;
                let mem = after.saturating_sub(before).max(estimated_floor_bytes);
                if ready_tx.send(Ok(mem)).is_err() {
                    backend.with_autoreleasepool(|| {
                        drop(model);
                        drop(vocos);
                    });
                    return;
                }

                let mut cached_ref: Option<(u64, Tensor<tensa::DefaultBackend>)> = None;

                let apply_edge_fade = |samples: &mut [f32]| {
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
                };

                while !shutdown_bg.load(Ordering::Acquire) {
                    let Some(cmd) = rx.blocking_recv() else {
                        break;
                    };
                    match cmd {
                        F5Command::Shutdown => break,
                        F5Command::Synthesize { job, reply } => {
                            let res = backend.with_autoreleasepool(|| {
                                let t0 = Instant::now();
                                let desired_key = job.lora.as_ref().map(LoraSource::cache_key);
                                if model.is_none() || desired_key != active_lora_key {
                                    model = None;
                                    active_lora_key = None;
                                    let loaded = load_model(job.lora.as_ref())?;
                                    model = Some(loaded);
                                    active_lora_key = desired_key;
                                }
                                let active_model = model
                                    .as_ref()
                                    .ok_or_else(|| "F5-TTS model is not loaded".to_owned())?;

                                let ref_mel = match &cached_ref {
                                    Some((h, t)) if *h == job.ref_hash => t.clone(),
                                    _ => {
                                        let ref_t = Tensor::from_slice_f32(
                                            &dev,
                                            &job.ref_wav_24k,
                                            [1, job.ref_wav_24k.len()],
                                        )
                                        .map_err(|e| e.to_string())?;
                                        let mel = vocos_mel_f5(&vocos, &ref_t)
                                            .map_err(|e| e.to_string())?;
                                        cached_ref = Some((job.ref_hash, mel.clone()));
                                        mel
                                    }
                                };

                                let ref_text_clean = normalize_ref_text(&job.ref_text);
                                let chunks_text = if job.auto_chunk {
                                    chunk_f5_text(&job.text, job.chunk_max_units)
                                } else {
                                    vec![job.text.clone()]
                                };
                                validate_chunk_budget(
                                    &chunks_text,
                                    ref_mel.dims()[1],
                                    &ref_text_clean,
                                    job.speed,
                                )?;
                                let opts = SampleOptions {
                                    use_epss: job.use_epss,
                                    cfg_skip_tail: job.cfg_skip_tail,
                                    tea_cache_thresh: job.tea_cache_thresh,
                                };
                                let mut chunk_wavs = Vec::with_capacity(chunks_text.len());
                                let mut effective_steps = job.steps;
                                for (ci, seg) in chunks_text.iter().enumerate() {
                                    let (wav, _frames, prof, _vocos_ms) =
                                        synthesize_f5_clip_with_options(
                                            &dev,
                                            active_model,
                                            &vocos,
                                            &tok,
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
                                    chunk_wavs.push(wav);
                                }
                                let wav = concat_with_crossfade(&chunk_wavs, 288);
                                let elapsed = t0.elapsed();
                                let duration_secs = wav.len() as f32 / TARGET_SR as f32;
                                let rtf = elapsed.as_secs_f32() / duration_secs.max(1e-3);
                                Ok((
                                    wav,
                                    F5SynthStats {
                                        sample_rate: TARGET_SR,
                                        duration_secs,
                                        elapsed_ms: u64::try_from(elapsed.as_millis())
                                            .unwrap_or(u64::MAX),
                                        rtf,
                                        steps: effective_steps,
                                        chunks: chunks_text.len(),
                                        has_lora: job.lora.is_some(),
                                    },
                                ))
                            });
                            let _ = reply.send(res);
                        }
                        F5Command::SynthesizeStream { job, stream_tx } => {
                            let res = backend.with_autoreleasepool(|| {
                                let t0 = Instant::now();
                                let desired_key = job.lora.as_ref().map(LoraSource::cache_key);
                                if model.is_none() || desired_key != active_lora_key {
                                    model = None;
                                    active_lora_key = None;
                                    let loaded = load_model(job.lora.as_ref())?;
                                    model = Some(loaded);
                                    active_lora_key = desired_key;
                                }
                                let active_model = model
                                    .as_ref()
                                    .ok_or_else(|| "F5-TTS model is not loaded".to_owned())?;

                                let ref_mel = match &cached_ref {
                                    Some((h, t)) if *h == job.ref_hash => t.clone(),
                                    _ => {
                                        let ref_t = Tensor::from_slice_f32(
                                            &dev,
                                            &job.ref_wav_24k,
                                            [1, job.ref_wav_24k.len()],
                                        )
                                        .map_err(|e| e.to_string())?;
                                        let mel = vocos_mel_f5(&vocos, &ref_t)
                                            .map_err(|e| e.to_string())?;
                                        cached_ref = Some((job.ref_hash, mel.clone()));
                                        mel
                                    }
                                };

                                let ref_text_clean = normalize_ref_text(&job.ref_text);
                                let chunks_text = if job.auto_chunk {
                                    chunk_f5_text(&job.text, job.chunk_max_units)
                                } else {
                                    vec![job.text.clone()]
                                };
                                validate_chunk_budget(
                                    &chunks_text,
                                    ref_mel.dims()[1],
                                    &ref_text_clean,
                                    job.speed,
                                )?;
                                let opts = SampleOptions {
                                    use_epss: job.use_epss,
                                    cfg_skip_tail: job.cfg_skip_tail,
                                    tea_cache_thresh: job.tea_cache_thresh,
                                };
                                let mut total_samples = 0usize;
                                let mut effective_steps = job.steps;
                                for (ci, seg) in chunks_text.iter().enumerate() {
                                    if shutdown_bg.load(Ordering::Acquire) {
                                        break;
                                    }
                                    let (mut wav, _frames, prof, _vocos_ms) =
                                        synthesize_f5_clip_with_options(
                                            &dev,
                                            active_model,
                                            &vocos,
                                            &tok,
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
                                    if chunks_text.len() > 1 {
                                        apply_edge_fade(&mut wav);
                                    }
                                    total_samples += wav.len();
                                    if !send_stream_event_bounded(
                                        &stream_tx,
                                        F5StreamEvent::Chunk(wav),
                                        &shutdown_bg,
                                        F5_STREAM_SEND_TIMEOUT,
                                    ) {
                                        break;
                                    }
                                }
                                let elapsed = t0.elapsed();
                                let duration_secs = total_samples as f32 / TARGET_SR as f32;
                                let rtf = elapsed.as_secs_f32() / duration_secs.max(1e-3);
                                tracing::debug!(
                                    duration_secs,
                                    elapsed_ms =
                                        u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX),
                                    rtf,
                                    steps = effective_steps,
                                    chunks = chunks_text.len(),
                                    has_lora = job.lora.is_some(),
                                    "f5-tts streaming synthesis completed"
                                );
                                Ok(())
                            });
                            match res {
                                Ok(()) => {
                                    let _ = send_stream_event_bounded(
                                        &stream_tx,
                                        F5StreamEvent::Done,
                                        &shutdown_bg,
                                        F5_STREAM_TERMINAL_SEND_TIMEOUT,
                                    );
                                }
                                Err(err) => {
                                    let _ = send_stream_event_bounded(
                                        &stream_tx,
                                        F5StreamEvent::Error(err),
                                        &shutdown_bg,
                                        F5_STREAM_TERMINAL_SEND_TIMEOUT,
                                    );
                                }
                            }
                        }
                    }
                }

                backend.with_autoreleasepool(|| {
                    drop(cached_ref);
                    drop(model);
                    drop(vocos);
                });
                tracing::info!(
                    allocated_mib = backend.current_allocated_bytes() / (1024 * 1024),
                    "f5-tts-gpu actor shut down cleanly and reclaimed GPU memory"
                );
            })
            .map_err(|err| RuntimeError::LoadFailed {
                id: model_id.clone(),
                reason: format!("failed to spawn f5-tts-gpu thread: {err}"),
            })?;

        let memory_bytes = ready_rx
            .blocking_recv()
            .map_err(|_| RuntimeError::LoadFailed {
                id: model_id.clone(),
                reason: "f5-tts-gpu thread exited before readiness".to_owned(),
            })?
            .map_err(|reason| RuntimeError::LoadFailed {
                id: model_id.clone(),
                reason,
            })?;

        Ok(Self {
            handle: F5TtsActorHandle {
                tx,
                admission: Arc::new(Semaphore::new(MAX_INFLIGHT_F5_JOBS)),
                voices_dir,
                default_lora,
            },
            shutdown,
            join: Some(join),
            memory_bytes,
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

impl LoadedModel for LoadedF5Tts {
    fn memory_bytes(&self) -> u64 {
        self.memory_bytes
    }

    fn capabilities(&self) -> &[ModelCapability] {
        &self.capabilities
    }

    fn runtime_metadata(&self) -> std::collections::BTreeMap<String, String> {
        let mut meta = std::collections::BTreeMap::new();
        meta.insert("sample_rate".to_owned(), format!("{TARGET_SR}Hz"));
        if self.handle.default_lora.is_some() {
            meta.insert("lora".to_owned(), "mounted".to_owned());
        }
        meta
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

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

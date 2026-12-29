//! On-demand F5-TTS v1 Base + Vocos24k GPU loader, hot-swappable LoRA synthesis actor,
//! and F5-TTS voice/LoRA library routes backed by [`tensa_runtime::ModelManager`].
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods)]

use std::{
    any::Any,
    collections::hash_map::DefaultHasher,
    fs,
    hash::{Hash, Hasher},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant, UNIX_EPOCH},
};

use axum::{
    Json,
    extract::{Path as AxumPath, State},
    http::{StatusCode, header},
    response::{IntoResponse, Response},
};
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use serde::Deserialize;
use tensa_audio_train::Vocos24k;
use tensa_core::Backend;
use tensa_f5_tts::{
    DEFAULT_F5_CHUNK_MAX_UNITS, F5Config, F5DiT, F5Tokenizer, F5VoiceMeta, F5VoiceName,
    F5VoiceStore, LoraConfig, MAX_LORA_BYTES, MAX_REF_TEXT_BYTES, MAX_REF_WAV_BYTES, SampleOptions,
    SaveF5VoiceInput, TARGET_SR, chunk_f5_text, compute_total_duration, concat_with_crossfade,
    decode_wav_bytes_24k_normalized, encode_wav_pcm16_24k_bytes, normalize_ref_text,
    synthesize_f5_clip_with_options, vocos_mel_f5,
};
use tensa_runtime::{
    LoadedModel, ModelCapability, ModelDescriptor, ModelLoader, Result as RuntimeResult,
    RuntimeError,
};
use tensa_server::{TensaServerState, routes::api_error};

/// Configured F5-TTS voice profile library directory stored in [`TensaServerState`] extensions so
/// both synthesis and `/v1/audio/f5tts/voices` routes share the exact same store root.
#[derive(Debug, Clone)]
pub struct F5VoiceStoreConfig(pub PathBuf);

fn resolve_voices_dir(state: &TensaServerState) -> PathBuf {
    state
        .extension::<F5VoiceStoreConfig>()
        .map_or_else(F5VoiceStore::default_dir, |cfg| cfg.0.clone())
}
use tensa_tensor::{Device, Tensor};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc, oneshot};

/// Maximum number of concurrent in-flight F5-TTS synthesis jobs allowed to hold loaded voice
/// snapshots (up to 128 MiB LoRA bytes each) in host memory at once.
const MAX_INFLIGHT_F5_JOBS: usize = 4;

/// Maximum number of auto-chunked sentences permitted in a single F5-TTS synthesis request.
const MAX_F5_CHUNKS_PER_REQUEST: usize = 32;

/// Maximum cumulative generated Log-Mel frames across all chunks in a single F5-TTS request
/// (`16_384` frames ~= 174 s at 24 kHz / hop 256, ~16 MiB f32 PCM), bounding both host memory
/// and single-request GPU actor occupancy.
const MAX_F5_TOTAL_GEN_FRAMES: usize = 16_384;

fn validate_chunk_budget(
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

fn send_stream_event_bounded(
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

/// Default F5-TTS Hugging Face Hub repository (`F5TTS_v1_Base`).
pub const F5_TTS_HF_REPO: &str = "SWivid/F5-TTS";

/// Companion Vocos 24 kHz neural vocoder repository.
pub const VOCOS_24K_HF_REPO: &str = "charactr/vocos-mel-24khz";

/// Resolves `(model_1250000.safetensors, vocab.txt)` inside either a flat F5-TTS directory
/// (`~/.cache/tensa/models/f5-tts-v1-base`) or an official `SWivid/F5-TTS` HF snapshot directory
/// (`<snapshot>/F5TTS_v1_Base/`).
#[must_use]
pub fn resolve_f5_checkpoint_files(dir: &Path) -> Option<(PathBuf, PathBuf)> {
    for base in [dir.to_path_buf(), dir.join("F5TTS_v1_Base")] {
        let model = base.join("model_1250000.safetensors");
        let vocab = base.join("vocab.txt");
        if model.is_file() && vocab.is_file() {
            return Some((model, vocab));
        }
    }
    None
}

fn find_hf_snapshot_file(repo: &str, rel_paths: &[&str]) -> Option<PathBuf> {
    let mut roots = Vec::new();
    if let Ok(hf_home) = std::env::var("HF_HOME") {
        let p = PathBuf::from(hf_home);
        roots.push(p.join("hub"));
        roots.push(p);
    }
    if let Some(home) = dirs::home_dir() {
        roots.push(home.join(".cache").join("huggingface").join("hub"));
    }
    let repo_dir_name = format!("models--{}", repo.replace('/', "--"));
    for root in roots {
        let repo_dir = root.join(&repo_dir_name);
        let snaps = repo_dir.join("snapshots");
        if !snaps.is_dir() {
            continue;
        }
        let mut candidates = Vec::new();
        if let Ok(main_ref) = fs::read_to_string(repo_dir.join("refs").join("main"))
            && let Ok(rev) = tensa_core::FileName::parse(main_ref.trim())
        {
            candidates.push(rev.join_to(&snaps));
        }
        if let Ok(rd) = fs::read_dir(&snaps) {
            let mut others: Vec<PathBuf> = rd
                .filter_map(std::result::Result::ok)
                .map(|e| e.path())
                .filter(|p| p.is_dir())
                .collect();
            others.sort();
            candidates.extend(others);
        }
        for snap in candidates {
            for rel in rel_paths {
                let candidate = snap.join(rel);
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
    }
    None
}

/// Resolves the default F5-TTS v1 Base checkpoint directory from local Tensa or HF caches.
#[must_use]
pub fn default_f5_model_dir() -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(home) = dirs::home_dir() {
        candidates.push(
            home.join(".cache")
                .join("tensa")
                .join("models")
                .join("f5-tts-v1-base"),
        );
    }
    if let Some(cache) = dirs::cache_dir() {
        candidates.push(cache.join("tensa").join("models").join("f5-tts-v1-base"));
    }
    for dir in candidates {
        if resolve_f5_checkpoint_files(&dir).is_some() {
            return Some(dir);
        }
    }
    find_hf_snapshot_file(
        F5_TTS_HF_REPO,
        &[
            "F5TTS_v1_Base/model_1250000.safetensors",
            "model_1250000.safetensors",
        ],
    )
    .and_then(|p| p.parent().map(Path::to_path_buf))
    .filter(|dir| resolve_f5_checkpoint_files(dir).is_some())
}

/// Resolves the companion `Vocos-mel-24khz` checkpoint file from an explicit path, local Tensa
/// model cache, or local Hugging Face Hub cache.
#[must_use]
pub fn resolve_vocos_file(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        if p.is_file() {
            return Some(p.to_path_buf());
        }
        let nested = p.join("model.safetensors");
        if nested.is_file() {
            return Some(nested);
        }
    }
    if let Some(home) = dirs::home_dir() {
        let p = home
            .join(".cache")
            .join("tensa")
            .join("models")
            .join("vocos-mel-24khz")
            .join("model.safetensors");
        if p.is_file() {
            return Some(p);
        }
    }
    if let Some(cache) = dirs::cache_dir() {
        let p = cache
            .join("tensa")
            .join("models")
            .join("vocos-mel-24khz")
            .join("model.safetensors");
        if p.is_file() {
            return Some(p);
        }
    }
    find_hf_snapshot_file(VOCOS_24K_HF_REPO, &["model.safetensors"])
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum LoraCacheKey {
    File {
        path: PathBuf,
        mtime_ns: u128,
        rank: usize,
        alpha_bits: u32,
    },
    Bytes {
        hash: u64,
        len: usize,
        rank: usize,
        alpha_bits: u32,
    },
}

#[derive(Debug, Clone)]
enum LoraSource {
    File {
        path: PathBuf,
        rank: usize,
        alpha: f32,
    },
    Bytes {
        hash: u64,
        bytes: Arc<Vec<u8>>,
        rank: usize,
        alpha: f32,
    },
}

impl LoraSource {
    fn rank(&self) -> usize {
        match self {
            Self::File { rank, .. } | Self::Bytes { rank, .. } => *rank,
        }
    }

    fn alpha(&self) -> f32 {
        match self {
            Self::File { alpha, .. } | Self::Bytes { alpha, .. } => *alpha,
        }
    }

    fn cache_key(&self) -> LoraCacheKey {
        match self {
            Self::File { path, rank, alpha } => {
                let mtime_ns = fs::metadata(path)
                    .and_then(|m| m.modified())
                    .ok()
                    .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                    .map_or(0, |d| d.as_nanos());
                LoraCacheKey::File {
                    path: path.clone(),
                    mtime_ns,
                    rank: *rank,
                    alpha_bits: alpha.to_bits(),
                }
            }
            Self::Bytes {
                hash,
                bytes,
                rank,
                alpha,
            } => LoraCacheKey::Bytes {
                hash: *hash,
                len: bytes.len(),
                rank: *rank,
                alpha_bits: alpha.to_bits(),
            },
        }
    }
}

fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut h = DefaultHasher::new();
    bytes.len().hash(&mut h);
    bytes.hash(&mut h);
    h.finish()
}

struct F5SynthJob {
    text: String,
    ref_wav_24k: Vec<f32>,
    ref_hash: u64,
    ref_text: String,
    lora: Option<LoraSource>,
    steps: usize,
    use_epss: bool,
    cfg: f32,
    cfg_skip_tail: usize,
    tea_cache_thresh: f32,
    sway: f32,
    speed: f32,
    auto_chunk: bool,
    chunk_max_units: usize,
    seed: u64,
    /// Bounded admission permit acquired before loading voice/LoRA bytes and held until synthesis
    /// completes or is cancelled.
    _admission: Option<OwnedSemaphorePermit>,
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

    async fn acquire_admission(&self) -> Result<OwnedSemaphorePermit, String> {
        Arc::clone(&self.admission)
            .acquire_owned()
            .await
            .map_err(|_| "F5-TTS GPU worker stopped".to_owned())
    }

    async fn synthesize(&self, job: F5SynthJob) -> Result<(Vec<f32>, F5SynthStats), String> {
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

    async fn synthesize_stream(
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

/// Parameters forwarded from `POST /v1/audio/speech` to the F5-TTS actor.
#[derive(Debug)]
pub struct F5SynthParams<'a> {
    /// Target text to synthesize.
    pub text: &'a str,
    /// Optional saved F5-TTS voice profile name.
    pub voice: Option<&'a str>,
    /// Optional inline reference WAV bytes for one-shot zero-shot cloning.
    pub ref_wav: Option<&'a [u8]>,
    /// Optional transcript corresponding to `ref_wav`.
    pub ref_text: Option<&'a str>,
    /// ODE NFE steps (`1..=64`, default `16`).
    pub steps: usize,
    /// Enable official F5-TTS EPSS step schedule (default `true`).
    pub use_epss: bool,
    /// Classifier-Free Guidance strength (`0.0..=6.0`, default `2.0`).
    pub cfg: f32,
    /// Number of final ODE steps to run conditional-only (`B=1`, default `0`).
    pub cfg_skip_tail: usize,
    /// TeaCache relative-L1 threshold (`0.0` disables; typical fast range `0.08..=0.16`).
    pub tea_cache_thresh: f32,
    /// Sway sampling coefficient (default `-1.0`).
    pub sway: f32,
    /// Speaking rate multiplier (`0.5..=2.0`, default `1.0`).
    pub speed: f32,
    /// Enable punctuation auto-chunking across long sentences (default `true`).
    pub auto_chunk: bool,
    /// Weighted character unit cap per chunk (default `70`).
    pub chunk_max_units: usize,
    /// Deterministic RNG seed.
    pub seed: u64,
    /// Output format (`"wav"` or `"pcm"`).
    pub format: &'a str,
}

/// Completed F5-TTS synthesis payload ready for HTTP response emission.
#[derive(Debug)]
pub struct F5SynthOutcome {
    /// MIME content type (`"audio/wav"` or `"audio/pcm"`).
    pub content_type: &'static str,
    /// File extension (`"wav"` or `"pcm"`).
    pub ext: &'static str,
    /// Encoded audio bytes.
    pub payload: Vec<u8>,
    /// Synthesis telemetry.
    pub stats: F5SynthStats,
}

fn f32_pcm_to_s16le(samples: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len().saturating_mul(2));
    for &sample in samples {
        let clamped = sample.clamp(-1.0, 1.0);
        #[allow(clippy::cast_possible_truncation)]
        let i16_val = (clamped * 32767.0).round() as i16;
        out.extend_from_slice(&i16_val.to_le_bytes());
    }
    out
}

async fn build_f5_job(
    handle: &F5TtsActorHandle,
    params: &F5SynthParams<'_>,
) -> Result<F5SynthJob, String> {
    if !(0.5..=2.0).contains(&params.speed) {
        return Err("`speed` must be in 0.5..=2.0 for F5-TTS".to_owned());
    }
    if !(0.0..=6.0).contains(&params.cfg) || !params.cfg.is_finite() {
        return Err("`cfg` must be finite and in 0.0..=6.0".to_owned());
    }
    if !params.sway.is_finite() {
        return Err("`sway` must be finite".to_owned());
    }
    if !params.tea_cache_thresh.is_finite() || !(0.0..=0.5).contains(&params.tea_cache_thresh) {
        return Err("`teaCacheThresh` must be finite and in 0.0..=0.5".to_owned());
    }
    let steps = params.steps.clamp(1, 64);
    let chunk_max_units = if params.chunk_max_units == 0 {
        DEFAULT_F5_CHUNK_MAX_UNITS
    } else {
        params.chunk_max_units.clamp(24, 300)
    };

    // Acquire a bounded admission permit BEFORE loading/decoding reference WAV and up to
    // 128 MiB of LoRA safetensors into memory so concurrent request bursts cannot exhaust RAM.
    let admission_permit = handle.acquire_admission().await?;

    let (ref_wav_24k, ref_hash, ref_text, lora) = if let Some(raw_wav) = params.ref_wav {
        let ref_txt = params
            .ref_text
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                "F5-TTS requires `refText` (or `promptText`) matching the uploaded reference WAV"
                    .to_owned()
            })?;
        if ref_txt.len() > MAX_REF_TEXT_BYTES {
            return Err(format!(
                "`refText` exceeds maximum length ({MAX_REF_TEXT_BYTES} bytes)"
            ));
        }
        let ref_txt = ref_txt.to_owned();
        let hash = hash_bytes(raw_wav);
        let raw_owned = raw_wav.to_vec();
        let (wav_24k, _) =
            tokio::task::spawn_blocking(move || decode_wav_bytes_24k_normalized(&raw_owned))
                .await
                .map_err(|e| format!("WAV decode worker failed: {e}"))?
                .map_err(|e| e.to_string())?;
        let default_lora = handle
            .default_lora()
            .cloned()
            .map(|(path, rank, alpha)| LoraSource::File { path, rank, alpha });
        (wav_24k, hash, ref_txt, default_lora)
    } else if let Some(voice_raw) = params.voice.map(str::trim).filter(|s| !s.is_empty()) {
        let vname = F5VoiceName::parse(voice_raw).map_err(|e| e.to_string())?;
        let voices_dir = handle.voices_dir().to_path_buf();
        let loaded = tokio::task::spawn_blocking(move || {
            let store = F5VoiceStore::open(voices_dir)?;
            let snap = store.load_snapshot(&vname)?;
            let hash = hash_bytes(&snap.ref_wav_bytes);
            let (wav_24k, _) = decode_wav_bytes_24k_normalized(&snap.ref_wav_bytes)?;
            let lora = snap.lora_bytes.map(|bytes| LoraSource::Bytes {
                hash: hash_bytes(&bytes),
                bytes: Arc::new(bytes),
                rank: snap.meta.lora_rank,
                alpha: snap.meta.lora_alpha,
            });
            Ok::<_, tensa_audio_train::AudioTrainError>((snap.meta.ref_text, wav_24k, hash, lora))
        })
        .await
        .map_err(|e| format!("voice load worker failed: {e}"))?
        .map_err(|e| e.to_string())?;
        let (ref_text, wav_24k, hash, lora) = loaded;
        (wav_24k, hash, ref_text, lora)
    } else {
        return Err(
            "F5-TTS requires either a saved `voice` profile or inline `refAudioBase64` + `refText`"
                .to_owned(),
        );
    };

    let ref_text_clean = normalize_ref_text(&ref_text);
    let est_ref_frames = (ref_wav_24k.len() / 256).max(1);
    let preview_chunks = if params.auto_chunk {
        chunk_f5_text(params.text, chunk_max_units)
    } else {
        vec![params.text.to_owned()]
    };
    validate_chunk_budget(
        &preview_chunks,
        est_ref_frames,
        &ref_text_clean,
        params.speed,
    )?;

    Ok(F5SynthJob {
        text: params.text.to_owned(),
        ref_wav_24k,
        ref_hash,
        ref_text,
        lora,
        steps,
        use_epss: params.use_epss,
        cfg: params.cfg,
        cfg_skip_tail: params.cfg_skip_tail.min(steps.saturating_sub(1)),
        tea_cache_thresh: params.tea_cache_thresh,
        sway: params.sway,
        speed: params.speed,
        auto_chunk: params.auto_chunk,
        chunk_max_units,
        seed: params.seed,
        _admission: Some(admission_permit),
    })
}

/// Executes one F5-TTS synthesis request via the GPU actor, resolving either inline reference
/// audio or a saved [`F5VoiceStore`] profile (with optional hot-swapped LoRA adapter).
///
/// # Errors
/// Returns a human-readable error message on missing reference audio, unknown voice, or GPU error.
pub async fn synthesize_f5tts(
    handle: &F5TtsActorHandle,
    params: F5SynthParams<'_>,
) -> Result<F5SynthOutcome, String> {
    let job = build_f5_job(handle, &params).await?;
    let (samples, stats) = handle.synthesize(job).await?;

    let (content_type, payload, ext) = if params.format == "pcm" {
        ("audio/pcm", f32_pcm_to_s16le(&samples), "pcm")
    } else {
        let wav = encode_wav_pcm16_24k_bytes(&samples).map_err(|e| e.to_string())?;
        ("audio/wav", wav, "wav")
    };
    Ok(F5SynthOutcome {
        content_type,
        ext,
        payload,
        stats,
    })
}

/// Starts sentence-chunked streaming F5-TTS synthesis returning incremental 24 kHz `f32` PCM
/// chunks for low-TTFA streaming playback.
///
/// # Errors
/// Returns a human-readable error message on invalid parameters, unknown voice, or worker stop.
pub async fn synthesize_f5tts_stream(
    handle: &F5TtsActorHandle,
    params: F5SynthParams<'_>,
) -> Result<mpsc::Receiver<F5StreamEvent>, String> {
    let job = build_f5_job(handle, &params).await?;
    handle.synthesize_stream(job).await
}

/// Lists saved F5-TTS voice profiles from the configured store without blocking Tokio workers.
pub async fn list_f5tts_voices(state: &TensaServerState) -> Vec<F5VoiceMeta> {
    let root = resolve_voices_dir(state);
    tokio::task::spawn_blocking(move || {
        F5VoiceStore::open(root)
            .and_then(|s| s.list())
            .unwrap_or_default()
    })
    .await
    .unwrap_or_default()
}

/// `GET /v1/audio/f5tts/voices` — list saved F5-TTS voice profiles.
pub async fn handle_list_f5tts_voices(State(state): State<TensaServerState>) -> impl IntoResponse {
    let voices = list_f5tts_voices(&state).await;
    Json(serde_json::json!({ "voices": voices }))
}

/// JSON request payload for `POST /v1/audio/f5tts/voices`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SaveF5VoiceRequest {
    name: String,
    #[serde(default)]
    description: Option<String>,
    #[serde(alias = "ref_text", alias = "promptText", alias = "prompt_text")]
    ref_text: String,
    #[serde(alias = "ref_audio_base64", alias = "refAudioWavBase64")]
    ref_audio_base64: String,
    #[serde(default, alias = "lora_base64", alias = "loraSafetensorsBase64")]
    lora_base64: Option<String>,
    #[serde(default = "default_lora_rank", alias = "lora_rank")]
    lora_rank: usize,
    #[serde(default = "default_lora_alpha", alias = "lora_alpha")]
    lora_alpha: f32,
    #[serde(default, alias = "default_steps")]
    default_steps: Option<usize>,
    #[serde(default, alias = "default_cfg")]
    default_cfg: Option<f32>,
}

const fn default_lora_rank() -> usize {
    16
}

const fn default_lora_alpha() -> f32 {
    32.0
}

fn decode_b64_capped(raw: &str, max_bytes: usize, label: &str) -> Result<Vec<u8>, Response> {
    let trimmed = raw.trim();
    let payload = trimmed
        .split_once(',')
        .map_or(trimmed, |(_, rhs)| rhs.trim());
    let max_b64_len = max_bytes.saturating_mul(4).div_ceil(3).saturating_add(16);
    if payload.len() > max_b64_len {
        return Err(api_error(
            StatusCode::PAYLOAD_TOO_LARGE,
            "payload_too_large",
            format!("{label} exceeds maximum size ({max_bytes} bytes)"),
        ));
    }
    let bytes = BASE64.decode(payload).map_err(|_| {
        api_error(
            StatusCode::BAD_REQUEST,
            "invalid_base64",
            format!("{label} is not valid base64"),
        )
    })?;
    if bytes.len() > max_bytes {
        return Err(api_error(
            StatusCode::PAYLOAD_TOO_LARGE,
            "payload_too_large",
            format!("{label} exceeds maximum size ({max_bytes} bytes)"),
        ));
    }
    Ok(bytes)
}

/// `POST /v1/audio/f5tts/voices` — save a reusable F5-TTS voice profile (reference WAV +
/// transcript + optional LoRA `.safetensors` adapter).
pub async fn handle_save_f5tts_voice(
    State(state): State<TensaServerState>,
    Json(req): Json<SaveF5VoiceRequest>,
) -> Response {
    save_f5tts_voice_in_dir(resolve_voices_dir(&state), req).await
}

async fn save_f5tts_voice_in_dir(root: PathBuf, req: SaveF5VoiceRequest) -> Response {
    let name = match F5VoiceName::parse(&req.name) {
        Ok(n) => n,
        Err(err) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_voice_name",
                err.to_string(),
            );
        }
    };
    let ref_wav_bytes =
        match decode_b64_capped(&req.ref_audio_base64, MAX_REF_WAV_BYTES, "refAudioBase64") {
            Ok(b) => b,
            Err(resp) => return resp,
        };
    let lora_bytes = match req
        .lora_base64
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(raw) => match decode_b64_capped(raw, MAX_LORA_BYTES, "loraBase64") {
            Ok(b) => Some(b),
            Err(resp) => return resp,
        },
        None => None,
    };

    match tokio::task::spawn_blocking(move || {
        let store = F5VoiceStore::open(root)?;
        store.save(SaveF5VoiceInput {
            name,
            description: req.description,
            ref_text: req.ref_text,
            ref_wav_bytes,
            lora_bytes,
            lora_rank: req.lora_rank,
            lora_alpha: req.lora_alpha,
            default_steps: req.default_steps,
            default_cfg: req.default_cfg,
        })
    })
    .await
    {
        Ok(Ok(meta)) => (StatusCode::CREATED, Json(meta)).into_response(),
        Ok(Err(err)) => api_error(
            StatusCode::BAD_REQUEST,
            "f5tts_voice_save_failed",
            err.to_string(),
        ),
        Err(err) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "voice_worker_panicked",
            err.to_string(),
        ),
    }
}

/// `GET /v1/audio/f5tts/voices/{name}/audio` — stream the saved 24 kHz reference WAV for preview.
pub async fn handle_get_f5tts_voice_audio(
    State(state): State<TensaServerState>,
    AxumPath(raw_name): AxumPath<String>,
) -> Response {
    get_f5tts_voice_audio_in_dir(resolve_voices_dir(&state), raw_name).await
}

async fn get_f5tts_voice_audio_in_dir(root: PathBuf, raw_name: String) -> Response {
    let name = match F5VoiceName::parse(&raw_name) {
        Ok(n) => n,
        Err(err) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_voice_name",
                err.to_string(),
            );
        }
    };
    match tokio::task::spawn_blocking(move || {
        let store = F5VoiceStore::open(root)?;
        store.read_ref_wav(&name)
    })
    .await
    {
        Ok(Ok(wav)) => ([(header::CONTENT_TYPE, "audio/wav")], wav).into_response(),
        Ok(Err(err)) => api_error(StatusCode::NOT_FOUND, "voice_not_found", err.to_string()),
        Err(err) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "voice_worker_panicked",
            err.to_string(),
        ),
    }
}

/// `DELETE /v1/audio/f5tts/voices/{name}` — atomically delete an F5-TTS voice profile and its
/// LoRA weights.
pub async fn handle_delete_f5tts_voice(
    State(state): State<TensaServerState>,
    AxumPath(raw_name): AxumPath<String>,
) -> Response {
    delete_f5tts_voice_in_dir(resolve_voices_dir(&state), raw_name).await
}

async fn delete_f5tts_voice_in_dir(root: PathBuf, raw_name: String) -> Response {
    let name = match F5VoiceName::parse(&raw_name) {
        Ok(n) => n,
        Err(err) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_voice_name",
                err.to_string(),
            );
        }
    };
    let name_str = name.as_str().to_owned();
    match tokio::task::spawn_blocking(move || {
        let store = F5VoiceStore::open(root)?;
        store.delete(&name)
    })
    .await
    {
        Ok(Ok(())) => {
            Json(serde_json::json!({ "deleted": true, "name": name_str })).into_response()
        }
        Ok(Err(err)) => api_error(StatusCode::NOT_FOUND, "voice_not_found", err.to_string()),
        Err(err) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "voice_worker_panicked",
            err.to_string(),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_f5tts_voice_http_handlers_full_lifecycle_and_validation() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let root = tmp.path().to_path_buf();

        let samples: Vec<f32> = (0..4800)
            .map(|i| ((i as f32) * 0.04).sin() * 0.25)
            .collect();
        let wav_bytes = encode_wav_pcm16_24k_bytes(&samples).expect("wav");
        let zeros = vec![0u8; 16 * 4 * 4];
        let tv = safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![16, 4], &zeros)
            .expect("tv");
        let lora_bytes =
            safetensors::serialize([("blocks.0.attn.to_q.lora_a", tv)], None).expect("st");

        let bad = save_f5tts_voice_in_dir(
            root.clone(),
            SaveF5VoiceRequest {
                name: "../escape".to_owned(),
                description: None,
                ref_text: "hello".to_owned(),
                ref_audio_base64: BASE64.encode(&wav_bytes),
                lora_base64: None,
                lora_rank: 16,
                lora_alpha: 32.0,
                default_steps: None,
                default_cfg: None,
            },
        )
        .await;
        assert_eq!(bad.status(), StatusCode::BAD_REQUEST);

        let created = save_f5tts_voice_in_dir(
            root.clone(),
            SaveF5VoiceRequest {
                name: "studio_speaker".to_owned(),
                description: Some("Bilingual LoRA".to_owned()),
                ref_text: "Hello world.".to_owned(),
                ref_audio_base64: BASE64.encode(&wav_bytes),
                lora_base64: Some(BASE64.encode(&lora_bytes)),
                lora_rank: 16,
                lora_alpha: 32.0,
                default_steps: Some(6),
                default_cfg: Some(0.0),
            },
        )
        .await;
        assert_eq!(created.status(), StatusCode::CREATED);

        let audio = get_f5tts_voice_audio_in_dir(root.clone(), "studio_speaker".to_owned()).await;
        assert_eq!(audio.status(), StatusCode::OK);

        let del = delete_f5tts_voice_in_dir(root.clone(), "studio_speaker".to_owned()).await;
        assert_eq!(del.status(), StatusCode::OK);
        assert!(!root.join("studio_speaker").exists());
    }

    #[test]
    fn test_send_stream_event_bounded_abandons_stalled_channel() {
        let (tx, _rx) = mpsc::channel::<F5StreamEvent>(1);
        let shutdown = AtomicBool::new(false);
        assert!(send_stream_event_bounded(
            &tx,
            F5StreamEvent::Chunk(vec![0.0]),
            &shutdown,
            Duration::from_millis(50),
        ));
        // Channel is now full with an unread receiver; bounded send must time out and return false
        // rather than blocking the shared GPU worker thread forever.
        let t0 = Instant::now();
        assert!(!send_stream_event_bounded(
            &tx,
            F5StreamEvent::Chunk(vec![1.0]),
            &shutdown,
            Duration::from_millis(30),
        ));
        assert!(t0.elapsed() < Duration::from_secs(1));
    }

    #[test]
    fn test_validate_chunk_budget_rejects_excessive_chunks_and_frames() {
        let normal = vec!["你好，这是一个正常测试句子。".to_owned(); 3];
        assert!(validate_chunk_budget(&normal, 300, "参考文本。 ", 1.0).is_ok());

        // Exceeds MAX_F5_CHUNKS_PER_REQUEST
        let many_chunks = vec!["短句。".to_owned(); MAX_F5_CHUNKS_PER_REQUEST + 1];
        assert!(validate_chunk_budget(&many_chunks, 300, "参考文本。 ", 1.0).is_err());

        // Adversarial 1-byte refText with long ref_frames inflating cumulative gen frames
        let inflated = vec!["This is a 24-char piece.".to_owned(); 10];
        assert!(validate_chunk_budget(&inflated, 300, "a", 1.0).is_err());
    }
}

//! Unified `tensa` CLI and multi-model local inference daemon (`clade:RFC-109`).
//!
//! Single binary hosting:
//! - Unified GPU runtime (`tensa serve`) with on-demand model loading, RAII lease protection,
//!   memory-budget LRU eviction, idle TTL auto-unloading, and embedded Tensa Studio UI.
//! - Platform control commands (`hardware`, `ps`, `models`, `load`, `unload`, `jobs`, `pull`).
//! - Capability commands (`chat`, plus `tts`, `asr`, `music`, `video`, `svg` wired for P2–P4).
#![forbid(unsafe_code)]

mod audio;
mod audio_verify;
mod chat;
mod client;
mod hf_hub_io;
mod hub;
mod plugins;
mod train;
mod train_ops;
mod web;

use std::{
    io::{self, Write},
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand};
use secrecy::SecretString;
use tensa_core::Backend;
use tensa_runtime::{ArtifactStore, BackendMemoryDriver, JobManager, ModelManager, RuntimeConfig};
use tensa_server::{PluginContext, TensaServerState, build_unified_router_with_extensions};
use tower_http::services::{ServeDir, ServeFile};

use crate::{
    audio::{
        AsrCliOptions, DecideCliOptions, EmbedCliOptions, ImageCliOptions, MusicCliOptions,
        RealtimeCliOptions, SvgCliOptions, TtsCliOptions, VideoCliOptions, run_asr, run_decide,
        run_embed, run_image, run_music, run_realtime, run_svg, run_tts, run_video,
    },
    chat::{ChatCliOptions, run_chat},
    client::TensaClient,
    hub::{DEFAULT_MODEL_PRESET, HubOptions, resolve_or_download_model},
};

const VERSION: &str = env!("CARGO_PKG_VERSION");
const DEFAULT_URL: &str = "http://127.0.0.1:8420";
const GIB: u64 = 1024 * 1024 * 1024;

#[derive(Debug, Parser)]
#[command(
    name = "tensa",
    version = VERSION,
    about = "Unified native Rust GPU AI runtime — zero-PyTorch fine-tuning & multimodal inference \
             (LLM, TTS, ASR, Music, Video, SVG)"
)]
struct Cli {
    /// Base URL of a running `tensa serve` daemon.
    #[arg(long, env = "TENSA_URL", default_value = DEFAULT_URL, global = true)]
    url: String,

    /// Enable verbose (`info`-level) diagnostic logging on CLI commands.
    #[arg(long, global = true)]
    verbose: bool,

    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Args)]
struct ServeArgs {
    /// Bind address (`host:port`).
    #[arg(long, default_value = "127.0.0.1:8420")]
    bind: SocketAddr,
    /// Open Tensa Studio in the default web browser once the server is listening.
    #[arg(long)]
    open: bool,
    /// Explicit GPU memory budget in GiB (defaults to 78% of recommended working set).
    #[arg(long)]
    memory_budget_gib: Option<u64>,
    /// Default idle TTL in seconds before unpinned models are automatically unloaded.
    #[arg(long, default_value_t = 300)]
    keep_alive_s: u64,
    /// Pre-load registered models immediately at startup instead of waiting for first request.
    #[arg(long)]
    preload: bool,
    /// Local data directory for SQLite history, conversations, and generated artifacts.
    #[arg(long)]
    data_dir: Option<PathBuf>,
    /// Optional Unix Domain Socket path for zero-port local CLI access.
    #[arg(long)]
    uds: Option<PathBuf>,
    /// Optional YAML configuration file for Qwen4 chat server parameters.
    #[arg(long)]
    config: Option<PathBuf>,
    /// Optional local Qwen4 checkpoint directory (auto-detects local HF cache when omitted).
    #[arg(long)]
    qwen4_model_dir: Option<PathBuf>,
    /// Optional explicit `tokenizer.json` path for Qwen4.
    #[arg(long)]
    tokenizer: Option<PathBuf>,
    /// Model ID exposed in `/v1/runtime/models` for Qwen4.
    #[arg(long, default_value = "qwen4-35b-a3b")]
    qwen4_model_id: String,
    /// Optional load-time bit-width override for Qwen4 dense weights (`native`, `6`, or `4`).
    /// Default (`native`) keeps lossless 8-bit dense weights; `4` enables AWQ-INT4-parity
    /// high-batch throughput (`clade:RFC-131` M1).
    #[arg(long, env = "TENSA_DENSE_BITS")]
    dense_bits: Option<String>,
    /// Policy for 1M-context paged Q4 + INT8 indexer + NVMe cold-page KV caching for Qwen4:
    /// `auto` (default: enables automatically above `--qwen4-paged-kv-threshold`, keeping <= 32K
    /// on lossless BF16 + continuous batching), `on` (always paged), or `off` (always contiguous).
    #[arg(long, env = "TENSA_QWEN4_PAGED_KV")]
    qwen4_paged_kv: Option<String>,
    /// Context length threshold (tokens) above which `--qwen4-paged-kv=auto` activates paged Q4 +
    /// NVMe KV (default: `32768`).
    #[arg(long, env = "TENSA_QWEN4_PAGED_KV_THRESHOLD")]
    qwen4_paged_kv_threshold: Option<u32>,
    /// Hot-pool token capacity per Qwen4 QSA layer when paged KV is active (default: `16384`).
    #[arg(long, env = "TENSA_QWEN4_KV_HOT_TOKENS")]
    qwen4_kv_hot_tokens: Option<u32>,
    /// Optional NVMe spill directory for Qwen4 cold KV pages (lazily created on first eviction).
    #[arg(long, env = "TENSA_QWEN4_KV_SPILL_DIR")]
    qwen4_kv_spill_dir: Option<PathBuf>,
    /// Optional persistent directory for named Qwen4 NVMe KV snapshots (`/v1/state/{id}/save` &
    /// `/v1/state/load`).
    #[arg(long, env = "TENSA_QWEN4_KV_SNAPSHOT_DIR")]
    qwen4_kv_snapshot_dir: Option<PathBuf>,
    /// Optional local DFlash2 parallel speculative draft checkpoint directory (default: off).
    #[arg(long, env = "TENSA_DFLASH2_DIR")]
    dflash2_dir: Option<PathBuf>,
    /// Optional DFlash2 draft weight format (`mxfp4`, `bf16`, `q4`, `q8`; default: `mxfp4`).
    #[arg(long, env = "TENSA_DFLASH2_FORMAT")]
    dflash2_format: Option<String>,
    /// Stream Layer-1 PLE n-gram rows on demand via `pread` instead of loading the 12.23 GiB GPU
    /// table (saves ~12.2 GiB VRAM & ~5 s cold load; default: off).
    #[arg(long, env = "TENSA_PLE_DISK")]
    ple_disk: bool,
    /// Optional local Gemma 4 Dense (`E2B`/`E4B`/`12B`/`31B`) checkpoint directory (auto-detects
    /// cached official HuggingFace Gemma 4 instruct snapshots when omitted).
    #[arg(long, env = "GEMMA4_MODEL_DIR")]
    gemma4_model_dir: Option<PathBuf>,
    /// Model ID exposed in `/v1/models` and `/v1/runtime/models` for Gemma 4.
    #[arg(long, default_value = "gemma4")]
    gemma4_model_id: String,
    /// Weight quantization for Gemma 4 (`bf16`, `q8`, or `q4`; default: `bf16`).
    #[arg(long, default_value = "bf16")]
    gemma4_quant: String,
    /// Disable Gemma 4 vision tower loading (text-only mode, saves vision VRAM).
    #[arg(long)]
    gemma4_no_vision: bool,
    /// Optional local Cohere Transcribe 2 ASR checkpoint directory (auto-detects HF cache).
    #[arg(long)]
    asr_model_dir: Option<PathBuf>,
    /// Model ID exposed in `/v1/runtime/models` for Cohere ASR.
    #[arg(long, default_value = "cohere-transcribe-nano")]
    asr_model_id: String,
    /// Optional trained Cohere ASR LM-Head LoRA adapter directory (`tensa train asr --out ...`).
    #[arg(long)]
    asr_lora: Option<PathBuf>,
    /// Optional VoxCPM2 TTS local directory or HF repo ID (auto-detects HF cache).
    #[arg(long)]
    tts_model: Option<String>,
    /// Model ID exposed in `/v1/runtime/models` for VoxCPM2 TTS.
    #[arg(long, default_value = "voxcpm2-8bit")]
    tts_model_id: String,
    /// Optional VoxCPM2 LoRA adapter checkpoint directory or `.safetensors` file.
    #[arg(long)]
    tts_lora: Option<PathBuf>,
    /// Optional IndexTTS-2.5 local checkpoint directory (auto-detects local HF cache).
    #[arg(long)]
    indextts_model_dir: Option<PathBuf>,
    /// Model ID exposed in `/v1/runtime/models` for IndexTTS-2.5.
    #[arg(long, default_value = "indextts-2.5")]
    indextts_model_id: String,
    /// Optional ACE-Music-V1-Flash local model directory (auto-detects `ACEMUSIC_MODELS_DIR`).
    #[arg(long, env = "ACEMUSIC_MODELS_DIR")]
    music_model_dir: Option<PathBuf>,
    /// Model ID exposed in `/v1/runtime/models` for ACE-Music.
    #[arg(long, default_value = "ace-music-v1-flash")]
    music_model_id: String,
    /// Optional LTX-2.5 local checkpoint directory (auto-detects `LTX_MODELS_DIR`).
    #[arg(long, env = "LTX_MODELS_DIR")]
    video_model_dir: Option<PathBuf>,
    /// Model ID exposed in `/v1/runtime/models` for LTX-2.5 video generation.
    #[arg(long, default_value = "ltx-2.5")]
    video_model_id: String,
    /// Optional Wan 2.2 FP8 / TI2V-5B local checkpoint directory (auto-detects `WAN_MODELS_DIR`
    /// and Hugging Face cache).
    #[arg(long, env = "WAN_MODELS_DIR")]
    wan_model_dir: Option<PathBuf>,
    /// Model ID exposed for explicit `--wan-model-dir`.
    #[arg(long, default_value = "wan-2.2-fp8")]
    wan_model_id: String,
    /// Optional FLUX.1-schnell local checkpoint directory (auto-detects `FLUX_MODELS_DIR`).
    #[arg(long, env = "FLUX_MODELS_DIR")]
    image_model_dir: Option<PathBuf>,
    /// Model ID exposed in `/v1/runtime/models` for FLUX.1-schnell image generation.
    #[arg(long, default_value = "flux-schnell")]
    image_model_id: String,
    /// Optional Unlimited-SVG local snapshot directory (auto-detects cached
    /// `baidu/Unlimited-SVG`).
    #[arg(long, env = "UNLIMITED_SVG_MODEL_DIR")]
    svg_model_dir: Option<PathBuf>,
    /// Model ID exposed in `/v1/runtime/models` for Unlimited-SVG vectorization.
    #[arg(long, default_value = "unlimited-svg")]
    svg_model_id: String,
    /// Decoder weight precision for Unlimited-SVG (`bf16`, `q8`, `q4`).
    #[arg(long, default_value = "q8")]
    svg_precision: String,
    /// Optional local Fish Audio Realtime1-Mini ATD checkpoint directory (auto-detects HF cache).
    #[arg(long, env = "FISH_ATD_MODEL_DIR")]
    fish_atd_model_dir: Option<PathBuf>,
    /// Optional local Fish Audio Realtime1-Mini Thinker checkpoint directory (auto-detects HF
    /// cache).
    #[arg(long, env = "FISH_THINKER_MODEL_DIR")]
    fish_thinker_model_dir: Option<PathBuf>,
    /// Optional local Strands Decider v2 checkpoint directory (auto-detects cached E2B/E4B/12B).
    #[arg(long, env = "STRANDS_DECIDER_MODEL_DIR")]
    decider_model_dir: Option<PathBuf>,
    /// Model ID exposed for explicit `--decider-model-dir`.
    #[arg(long, default_value = "strands-decider-e2b")]
    decider_model_id: String,
    /// Zero-overhead merged PEFT LoRA adapter(s) for Strands Decider (`NAME=PATH` or
    /// `NAME@BASE_ID=PATH`, repeatable or comma-separated via `TENSA_DECIDER_ADAPTERS`).
    #[arg(
        long = "decider-adapter",
        env = "TENSA_DECIDER_ADAPTERS",
        value_delimiter = ','
    )]
    decider_adapters: Vec<String>,
    /// Optional local EmbeddingGemma 2 checkpoint directory (auto-detects cached
    /// `google/embeddinggemma-2`).
    #[arg(long, env = "EMBED_MODEL_DIR")]
    embed_model_dir: Option<PathBuf>,
    /// Model ID exposed for EmbeddingGemma 2 on `POST /v1/embeddings`.
    #[arg(long, default_value = "embeddinggemma-2")]
    embed_model_id: String,
    /// Skip loading the EmbeddingGemma 2 vision tower (text-only mode, ~600 MiB VRAM).
    #[arg(long)]
    embed_no_vision: bool,
    /// Optional dense Causal LM directory or preset served at `/v1/lm/*` (and
    /// `/v1/chat/completions` when Qwen4 is not configured).
    #[arg(long)]
    lm_model: Option<String>,
    /// Model ID exposed for `--lm-model` (defaults to the `--lm-model` value).
    #[arg(long)]
    lm_model_id: Option<String>,
    /// Base quantization for `--lm-model` (`q4`, `q8`, or `bf16`).
    #[arg(long, default_value = "q4")]
    lm_quant: String,
    /// Pre-registered PEFT LoRA adapter(s) for `--lm-model` (`NAME=PATH`, repeatable).
    #[arg(long = "lm-adapter")]
    lm_adapters: Vec<String>,
    /// Pre-registered Context Cartridge(s) for `--lm-model` (`NAME=PATH`, repeatable).
    #[arg(long = "lm-cartridge")]
    lm_cartridges: Vec<String>,
    /// Pre-registered Model Router(s) for `/v1/route` (`NAME=PATH`, repeatable).
    #[arg(long = "lm-router")]
    lm_routers: Vec<String>,
    /// Optional Studio static frontend directory (falls back to embedded Studio UI).
    #[arg(long)]
    studio_dir: Option<PathBuf>,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Inspect local GPU hardware, backend tier, embedded Studio UI, and default memory budget.
    Hardware,
    /// Start the unified HTTP/SSE/UDS inference server and Tensa Studio UI.
    Serve(Box<ServeArgs>),
    /// Show live GPU memory usage and resident models on the running daemon.
    Ps,
    /// List all registered models and their capabilities/load states.
    Models,
    /// Pre-load a model into GPU memory on the running daemon.
    Load {
        /// Model identifier.
        model_id: String,
        /// Pin the model against LRU eviction and idle TTL expiry.
        #[arg(long)]
        pin: bool,
        /// Override idle TTL in seconds (`0` unloads immediately after each request).
        #[arg(long)]
        keep_alive_s: Option<u64>,
    },
    /// Unload one model (or `--all` idle models) to reclaim GPU memory immediately.
    Unload {
        /// Model identifier to unload.
        model_id: Option<String>,
        /// Unload every idle model.
        #[arg(long)]
        all: bool,
    },
    /// List or cancel asynchronous multimodal jobs.
    Jobs {
        /// Cancel the specified job ID.
        #[arg(long)]
        cancel: Option<String>,
    },
    /// Download a model preset or Hugging Face repository into the local cache.
    Pull {
        /// Preset name (`oq4e-mtp`, `4bit`) or Hugging Face `owner/repo`.
        #[arg(default_value = DEFAULT_MODEL_PRESET)]
        model: String,
        /// List built-in downloadable presets and exit.
        #[arg(long)]
        list: bool,
        /// Optional Hugging Face endpoint override.
        #[arg(long)]
        hf_endpoint: Option<String>,
        /// Query Hub for updates even when a local snapshot is cached.
        #[arg(long)]
        update: bool,
    },
    /// Interactive or one-shot terminal chat backed by `tensa serve` (`/v1/chat/completions`),
    /// or direct local GPU inference when `--lm-model` is provided.
    Chat {
        /// Model alias or ID (`qwen4-35b-a3b`, `qwen4-instant`, `qwen4-reasoner`).
        #[arg(long, short, default_value = "qwen4-35b-a3b")]
        model: String,
        /// Optional local dense Causal LM directory or preset (`deepseek-r1-1.5b`, `qwen3-0.6b`)
        /// to run directly on the local GPU without `tensa serve`.
        #[arg(long)]
        lm_model: Option<String>,
        /// Quantization for `--lm-model` (`q4`, `q8`, or `bf16`).
        #[arg(long, default_value = "q4")]
        quant: String,
        /// Optional PEFT LoRA adapter directory to hot-attach to `--lm-model`.
        #[arg(long)]
        adapter: Option<PathBuf>,
        /// Optional Context Cartridge soft-prefix directory to attach to `--lm-model`.
        #[arg(long)]
        cartridge: Option<PathBuf>,
        /// Optional system prompt.
        #[arg(long)]
        system: Option<String>,
        /// Sampling temperature.
        #[arg(long)]
        temperature: Option<f32>,
        /// Maximum output tokens per reply.
        #[arg(long, default_value_t = 4096)]
        max_tokens: usize,
        /// Reasoning effort (`off`, `low`, `high`, `xhigh`).
        #[arg(long)]
        reasoning_effort: Option<String>,
        /// Optional Bearer API key.
        #[arg(long, env = "TENSA_API_KEY", hide_env_values = true)]
        api_key: Option<String>,
        /// Optional one-shot prompt (enters interactive REPL when omitted).
        prompt: Option<String>,
    },
    /// Run a trained truncated-depth Model Router to select the optimal candidate model.
    Route {
        /// Local HF base model directory or preset (`deepseek-r1-1.5b`, `qwen3-0.6b`).
        #[arg(long)]
        model: String,
        /// Trained Model Router directory (`router.safetensors` + `router_config.json`).
        #[arg(long)]
        router: PathBuf,
        /// Base quantization (`q4`, `q8`, or `bf16`).
        #[arg(long, default_value = "q4")]
        quant: String,
        /// Cost-quality tradeoff weight `lambda >= 0` (`argmax_m (p_m - lambda * c_m)`).
        #[arg(long, default_value_t = 0.2)]
        lambda: f32,
        /// Print raw JSON output.
        #[arg(long)]
        json: bool,
        /// Query prompt to route.
        prompt: String,
    },
    /// Text-to-speech synthesis and voice cloning backed by `tensa serve` (`/v1/audio/speech`).
    Tts {
        /// Text to synthesize (omit when using `--list-voices`).
        text: Option<String>,
        /// List available built-in presets and saved cloned voices.
        #[arg(long)]
        list_voices: bool,
        /// Model ID override (defaults to the registered TTS model).
        #[arg(long, short)]
        model: Option<String>,
        /// Built-in preset ID or saved voice library name.
        #[arg(long, short = 'v')]
        voice: Option<String>,
        /// Natural-language style / voice-design instruction.
        #[arg(long)]
        instruct: Option<String>,
        /// Reference WAV file for zero-shot timbre cloning.
        #[arg(long)]
        ref_audio: Option<PathBuf>,
        /// Prompt WAV file for continuation ("Ultimate Cloning", pair with `--prompt-text`).
        #[arg(long)]
        prompt_audio: Option<PathBuf>,
        /// Verbatim transcript corresponding to `--prompt-audio`.
        #[arg(long)]
        prompt_text: Option<String>,
        /// Playback speed multiplier (`0.5..=2.0`).
        #[arg(long, default_value_t = 1.0)]
        speed: f32,
        /// Pitch fine-tuning in semitones (`-6.0..=+6.0`).
        #[arg(long, default_value_t = 0.0)]
        pitch: f32,
        /// 8-class emotion vector for IndexTTS-2.5 (`happy:0.6,calm:0.2` or 8 floats).
        #[arg(long)]
        emo: Option<String>,
        /// Emotion blending alpha for IndexTTS-2.5 (`0.0..=2.0`, default `1.0`).
        #[arg(long)]
        emo_alpha: Option<f32>,
        /// GPT sampling temperature for IndexTTS-2.5 (`0.05..=2.0`).
        #[arg(long)]
        temperature: Option<f32>,
        /// GPT top-k for IndexTTS-2.5 (`0..=8194`, default `3`).
        #[arg(long)]
        top_k: Option<u32>,
        /// Language hint (`zh` or `en`).
        #[arg(long, short)]
        language: Option<String>,
        /// Output audio format (`wav` or `pcm`).
        #[arg(long, default_value = "wav")]
        format: String,
        /// Optional per-request `X-Tensa-Keep-Alive` override (e.g. `0`, `60s`, `-1`).
        #[arg(long)]
        keep_alive: Option<String>,
        /// Output file path.
        #[arg(long, short, default_value = "out.wav")]
        output: PathBuf,
    },
    /// Automatic speech recognition, dual filler diff, and 10 ms alignment backed by `tensa serve`.
    Asr {
        /// Audio file path (WAV, MP3, FLAC, M4A/AAC, OGG, etc.).
        audio: PathBuf,
        /// Model ID override (defaults to the registered ASR model).
        #[arg(long, short)]
        model: Option<String>,
        /// Spoken language code (`auto`, `en`, `zh`, `ja`, `ko`, `de`, `fr`, `es`, ...).
        #[arg(long, short)]
        language: Option<String>,
        /// Response format (`text`, `json`, `verbose_json`, `srt`, `vtt`).
        #[arg(long, short, default_value = "text")]
        format: String,
        /// Use verbatim transcription mode (keeps fillers and hesitations).
        #[arg(long)]
        verbatim: bool,
        /// Include 10 ms word-level timestamps.
        #[arg(long)]
        timestamps: bool,
        /// Run single-encode dual-track (`verbatim` + `clean` + filler diff) transcription.
        #[arg(long)]
        dual: bool,
        /// Run decoder-free forced alignment against this reference transcript.
        #[arg(long)]
        align_text: Option<String>,
        /// Optional per-request `X-Tensa-Keep-Alive` override (e.g. `0`, `60s`, `-1`).
        #[arg(long)]
        keep_alive: Option<String>,
        /// Optional file path to save the output (prints to stdout when omitted).
        #[arg(long, short)]
        output: Option<PathBuf>,
    },
    /// Music generation (ACE-Music-V1-Flash) backed by `tensa serve` (`/v1/music/generations`).
    Music {
        /// Musical prompt / caption (omit when using `--preset` or `--list-presets`).
        prompt: Option<String>,
        /// Built-in style preset ID (e.g. `motif-tech`, `lofi-rain`).
        #[arg(long)]
        preset: Option<String>,
        /// List curated built-in music presets and exit.
        #[arg(long)]
        list_presets: bool,
        /// Optional lyrics (omit for instrumental music).
        #[arg(long)]
        lyrics: Option<String>,
        /// Target duration in seconds (`1..=600`).
        #[arg(long, short)]
        duration: Option<u16>,
        /// Target tempo in BPM (`20..=300`).
        #[arg(long)]
        bpm: Option<u16>,
        /// Optional deterministic RNG seed.
        #[arg(long)]
        seed: Option<u64>,
        /// Model ID override (defaults to the registered music model).
        #[arg(long, short)]
        model: Option<String>,
        /// Optional per-request `X-Tensa-Keep-Alive` override (e.g. `0`, `60s`, `-1`).
        #[arg(long)]
        keep_alive: Option<String>,
        /// Output 24-bit stereo 48 kHz WAV file path.
        #[arg(long, short, default_value = "song.wav")]
        output: PathBuf,
    },
    /// Video generation (LTX-2.5 audio-video or Wan 2.2 FP8 / TI2V-5B T2V+I2V) backed by
    /// `tensa serve` (`/v1/videos/generations`).
    Video {
        /// Video scene description prompt.
        prompt: String,
        /// Quality preset for LTX-2.5 (`draft`, `balanced`, `cinema`).
        #[arg(long, default_value = "balanced")]
        quality: String,
        /// Output pixel width (Wan 2.2: multiple of 16 for A14B or 32 for 5B).
        #[arg(long)]
        width: Option<usize>,
        /// Output pixel height (Wan 2.2: multiple of 16 for A14B or 32 for 5B).
        #[arg(long)]
        height: Option<usize>,
        /// Number of pixel video frames (`8*k+1` for LTX-2.5; `4*k+1` for Wan 2.2).
        #[arg(long, default_value_t = 49)]
        frames: usize,
        /// Output frame rate in Hz.
        #[arg(long, default_value_t = 24.0)]
        fps: f32,
        /// Denoising steps for Wan 2.2 (`4..=100`, default `8` for FP8 LoRA / `20` for 5B).
        #[arg(long)]
        steps: Option<usize>,
        /// Classifier-free guidance scale for Wan 2.2 (`1.0` for distilled LoRA, `5.0` standard).
        #[arg(long)]
        guidance_scale: Option<f32>,
        /// Negative prompt for Wan 2.2 classifier-free guidance.
        #[arg(long)]
        negative_prompt: Option<String>,
        /// FlowMatch timestep shift for Wan 2.2 (default `5.0`).
        #[arg(long)]
        shift: Option<f32>,
        /// Random seed.
        #[arg(long, default_value_t = 10)]
        seed: u64,
        /// Disable synchronized 48 kHz stereo audio generation (LTX-2.5).
        #[arg(long)]
        no_audio: bool,
        /// Optional first-frame keyframe image path (PNG/JPEG/WebP) for Image-to-Video (I2V).
        #[arg(long)]
        image: Option<PathBuf>,
        /// Optional last-frame keyframe image path for first-to-last frame interpolation.
        #[arg(long)]
        last_image: Option<PathBuf>,
        /// Anchor both first and last frames to `--image` to produce a seamless loop.
        #[arg(long)]
        loop_image: bool,
        /// Keyframe conditioning strength in `(0.0, 1.0]` (default `0.95`).
        #[arg(long)]
        conditioning_strength: Option<f32>,
        /// Model ID override (`wan-2.2-fp8`, `wan-2.2-5b`, `ltx-2.5`).
        #[arg(long, short)]
        model: Option<String>,
        /// Optional per-request `X-Tensa-Keep-Alive` override (e.g. `0`, `60s`, `-1`).
        #[arg(long)]
        keep_alive: Option<String>,
        /// Output MP4 file path.
        #[arg(long, short, default_value = "out.mp4")]
        output: PathBuf,
    },
    /// Image-to-SVG vectorization (Unlimited-SVG) backed by `tensa serve` (`/v1/svg/vectorize`).
    Svg {
        /// Input raster image path (PNG, JPEG, WebP, etc.).
        image: PathBuf,
        /// Maximum SVG tokens to generate (default: `8192`).
        #[arg(long)]
        max_tokens: Option<usize>,
        /// Sampling temperature (`0.0` for greedy deterministic output).
        #[arg(long)]
        temperature: Option<f32>,
        /// Nucleus sampling top-p (`0.0..=1.0`).
        #[arg(long)]
        top_p: Option<f32>,
        /// Optional deterministic RNG seed.
        #[arg(long)]
        seed: Option<u64>,
        /// Model ID override (defaults to the registered SVG model).
        #[arg(long, short)]
        model: Option<String>,
        /// Optional per-request `X-Tensa-Keep-Alive` override (e.g. `0`, `60s`, `-1`).
        #[arg(long)]
        keep_alive: Option<String>,
        /// Output `.svg` file path.
        #[arg(long, short, default_value = "out.svg")]
        output: PathBuf,
    },
    /// Text-to-Image generation (FLUX.1-schnell + runtime LoRA) via `/v1/images/generations`.
    Image {
        /// Image description prompt.
        prompt: String,
        /// Output image dimensions (`WxH`, multiples of 16, e.g. `1024x1024`, `1024x768`).
        #[arg(long, default_value = "1024x1024")]
        size: String,
        /// Number of denoising steps (`1..=50`, default `4` for FLUX.1-schnell).
        #[arg(long, default_value_t = 4)]
        steps: usize,
        /// Deterministic RNG seed.
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Runtime `.safetensors` LoRA adapter (`PATH` or `PATH:SCALE`, repeatable up to 8).
        #[arg(long = "lora")]
        loras: Vec<String>,
        /// Model ID override (defaults to the registered image model).
        #[arg(long, short)]
        model: Option<String>,
        /// Optional per-request `X-Tensa-Keep-Alive` override (e.g. `0`, `60s`, `-1`).
        #[arg(long)]
        keep_alive: Option<String>,
        /// Output PNG file path.
        #[arg(long, short, default_value = "image.png")]
        output: PathBuf,
    },
    /// Fish Audio Realtime1-Mini speech-in reasoning / audio-chat backed by `tensa serve`
    /// (`/v1/realtime/chat`).
    Realtime {
        /// Optional 16 kHz / 24 kHz / 48 kHz WAV audio file sent directly to Fish Thinker.
        #[arg(long, short)]
        wav: Option<PathBuf>,
        /// Optional text instruction or question accompanying `--wav` (or pure-text turn).
        prompt: Option<String>,
        /// System prompt for Fish Thinker.
        #[arg(long, default_value = "You are a helpful voice assistant.")]
        system: String,
        /// Disable `<think>` reasoning trace (faster verbatim / direct replies).
        #[arg(long)]
        no_think: bool,
        /// Maximum generated tokens (`1..=2048`).
        #[arg(long, default_value_t = 512)]
        max_tokens: usize,
        /// Optional per-request `X-Tensa-Keep-Alive` override (e.g. `0`, `60s`, `-1`).
        #[arg(long)]
        keep_alive: Option<String>,
    },
    /// Open the native Tensa Studio desktop client (`tensa-studio`) against the running daemon.
    Studio {
        /// Path to the `tensa-studio` binary (`TENSA_STUDIO_BIN`); by default it is looked for
        /// beside `tensa`, then on `PATH`.
        #[arg(long, env = "TENSA_STUDIO_BIN")]
        bin: Option<PathBuf>,
        /// API key forwarded to the client as `Authorization: Bearer` (`TENSA_API_KEY`).
        #[arg(long, env = "TENSA_API_KEY", hide_env_values = true)]
        api_key: Option<String>,
    },
    /// Strands Decider v2 System-1 structured decision / routing / scoring (`POST /v1/decide`).
    Decide {
        /// Text state evaluated by all questions.
        #[arg(long, short)]
        state: Option<String>,
        /// Image file path(s) attached to the state (PNG/JPEG/WEBP/GIF, repeatable).
        #[arg(long = "image", short = 'i')]
        images: Vec<PathBuf>,
        /// Binary yes/no (`noul`) question (repeatable).
        #[arg(long = "noul")]
        nouls: Vec<String>,
        /// Categorical choice (`QUESTION=opt1,opt2` or `QUESTION=opt1:desc,opt2:desc`,
        /// repeatable).
        #[arg(long = "choice")]
        choices: Vec<String>,
        /// Ordered score (`QUESTION=level0,level1,level2`, repeatable).
        #[arg(long = "score")]
        scores: Vec<String>,
        /// Optional path to a raw System-One JSON request file.
        #[arg(long = "json")]
        json_file: Option<PathBuf>,
        /// Model ID override (e.g. `strands-decider-e2b`, `strands-decider-e4b`,
        /// `strands-decider-12b`).
        #[arg(long, short)]
        model: Option<String>,
        /// Optional per-request `X-Tensa-Keep-Alive` override (e.g. `0`, `60s`, `-1`).
        #[arg(long)]
        keep_alive: Option<String>,
        /// Print raw JSON response instead of formatted probabilities.
        #[arg(long)]
        raw: bool,
    },
    /// Generate dense text or multimodal (text + image) embeddings (`POST /v1/embeddings`).
    Embed {
        /// Text input(s) to embed (pass multiple for batch embedding or `--cosine` comparison).
        inputs: Vec<String>,
        /// Image file path(s) to embed alongside optional text (PNG/JPEG/WEBP/GIF, repeatable).
        #[arg(long = "image", short = 'i')]
        images: Vec<PathBuf>,
        /// Model ID override (defaults to `embeddinggemma-2`).
        #[arg(long, short)]
        model: Option<String>,
        /// Optional Matryoshka (MRL) output dimension truncation (`1..=768`, e.g. `128`, `256`,
        /// `512`, `768`).
        #[arg(long, short = 'd')]
        dimensions: Option<usize>,
        /// Optional SentenceTransformers task prompt (`query`, `document`, `STS`,
        /// `Classification`, `Clustering`, `CodeRetrieval`, etc.).
        #[arg(long, short = 't')]
        task: Option<String>,
        /// Optional document title (`title: <TITLE> | text: <TEXT>`).
        #[arg(long)]
        title: Option<String>,
        /// Output vector encoding (`float` or `base64`).
        #[arg(long, default_value = "float")]
        encoding_format: String,
        /// Disable L2 normalization on output vectors.
        #[arg(long)]
        no_normalize: bool,
        /// Print pairwise cosine similarity matrix when embedding 2+ items.
        #[arg(long)]
        cosine: bool,
        /// Optional per-request `X-Tensa-Keep-Alive` override (e.g. `0`, `60s`, `-1`).
        #[arg(long)]
        keep_alive: Option<String>,
        /// Print raw OpenAI JSON response.
        #[arg(long)]
        raw: bool,
    },
    /// Native zero-PyTorch single-GPU training (`auto`, `sft`, `dpo`, `grpo`, `asr`, `router`,
    /// `cartridge`, `merge`, `runs`, `decider`).
    Train(train::TrainArgs),
    /// Native zero-PyTorch GPU audio quality, speaker similarity & bilingual ASR verification
    /// (UTMOS22 + CAM++ + Cohere-ASR + Welch spectral buzz audit).
    AudioVerify(audio_verify::AudioVerifyArgs),
    /// Train a PyTorch `torch.export` (ATen Core IR JSON + Safetensors) model natively on CPU,
    /// Apple Metal, or NVIDIA CUDA with zero Python runtime.
    #[cfg(feature = "train")]
    ImportTrain {
        /// Path to exported `.tensa_ir.json` graph file.
        #[arg(long)]
        ir: PathBuf,
        /// Optional path to initial `.safetensors` weights (random init when omitted).
        #[arg(long)]
        weights: Option<PathBuf>,
        /// Optional path to write updated `.safetensors` weights after training.
        #[arg(long)]
        out_weights: Option<PathBuf>,
        /// Target compute device (`auto`, `cpu`, `metal`, `cuda`).
        #[arg(long, default_value = "auto")]
        device: String,
        /// Optimizer (`adamw`, `sgd`, `muon`, `lion`).
        #[arg(long, default_value = "adamw")]
        optimizer: String,
        /// Number of optimization steps.
        #[arg(long, default_value_t = 20)]
        steps: usize,
        /// Learning rate.
        #[arg(long, default_value_t = 1e-2)]
        lr: f32,
        /// Deterministic Philox PRNG seed.
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Dataset tools: inspect & clean (`tensa data inspect`), synthesize (`tensa data synth`), or
    /// pre-tokenize into `mmap`-ready `*.tok.safetensors` (`tensa data pack`).
    Data(train::DataArgs),
    /// Quantitative offline evaluation comparing Base vs one or more PEFT LoRA adapters (NLL,
    /// perplexity, verifier pass rate, latency, and regressions).
    Eval(train::EvalArgs),
    /// Push a trained adapter, merged model, or dataset file/directory to Hugging Face Hub.
    Push {
        /// Local directory (e.g. `./my_adapter`) or file (e.g. `train.jsonl`,
        /// `train.tok.safetensors`).
        #[arg(long)]
        path: PathBuf,
        /// Target Hugging Face repository ID (`owner/name`).
        #[arg(long)]
        repo: String,
        /// Push as a dataset repository (`datasets/<owner>/<name>`) instead of a model repository.
        #[arg(long)]
        dataset: bool,
        /// Create the repository as private if it does not yet exist.
        #[arg(long)]
        private: bool,
        /// Commit summary message.
        #[arg(long, default_value = "Upload via tensa")]
        message: String,
        /// Optional Hugging Face endpoint override (defaults to `HF_ENDPOINT` or
        /// `https://huggingface.co`).
        #[arg(long)]
        hf_endpoint: Option<String>,
        /// Environment variable holding the Hugging Face write token.
        #[arg(long, default_value = "HF_TOKEN")]
        token_env: String,
    },
}

fn default_log_filter(is_serve: bool, verbose: bool) -> &'static str {
    if is_serve || verbose { "info" } else { "warn" }
}

fn browser_url_for_bind(bind: SocketAddr) -> String {
    match bind {
        SocketAddr::V4(v4) => {
            let host = if v4.ip().is_unspecified() {
                "127.0.0.1".to_owned()
            } else {
                v4.ip().to_string()
            };
            format!("http://{host}:{}", v4.port())
        }
        SocketAddr::V6(v6) => {
            let host = if v6.ip().is_unspecified() {
                "::1".to_owned()
            } else {
                v6.ip().to_string()
            };
            format!("http://[{host}]:{}", v6.port())
        }
    }
}

fn spawn_open_browser_when_ready(bind: SocketAddr) -> tokio::task::JoinHandle<()> {
    let base_url = browser_url_for_bind(bind);
    let health_url = format!("{base_url}/health");
    tokio::spawn(async move {
        let Ok(client) = reqwest::Client::builder()
            .timeout(Duration::from_millis(500))
            .build()
        else {
            return;
        };
        for _ in 0..100 {
            if let Ok(resp) = client.get(&health_url).send().await
                && resp.status().is_success()
            {
                if let Err(err) = open_in_browser(&base_url) {
                    tracing::warn!(url = %base_url, error = %err, "failed to launch browser for Tensa Studio");
                } else {
                    tracing::info!(url = %base_url, "opened Tensa Studio in default browser");
                }
                return;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        tracing::warn!(url = %base_url, "timed out waiting for server health check before opening browser");
    })
}

fn open_in_browser(url: &str) -> io::Result<()> {
    #[cfg(target_os = "macos")]
    let mut cmd = {
        let mut c = tokio::process::Command::new("open");
        c.arg(url);
        c
    };
    #[cfg(target_os = "linux")]
    let mut cmd = {
        let mut c = tokio::process::Command::new("xdg-open");
        c.arg(url);
        c
    };
    #[cfg(target_os = "windows")]
    let mut cmd = {
        let mut c = tokio::process::Command::new("cmd");
        c.args(["/C", "start", "", url]);
        c
    };
    cmd.stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()?;
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let is_serve = matches!(cli.command, Command::Serve(_));
    let default_filter = default_log_filter(is_serve, cli.verbose);
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new(default_filter)),
        )
        .init();

    match cli.command {
        Command::Hardware => cmd_hardware(),
        Command::Serve(args) => cmd_serve(*args).await,
        Command::Ps => cmd_ps(&cli.url).await,
        Command::Models => cmd_models(&cli.url).await,
        Command::Load {
            model_id,
            pin,
            keep_alive_s,
        } => cmd_load(&cli.url, &model_id, pin, keep_alive_s).await,
        Command::Unload { model_id, all } => cmd_unload(&cli.url, model_id.as_deref(), all).await,
        Command::Jobs { cancel } => cmd_jobs(&cli.url, cancel.as_deref()).await,
        Command::Pull {
            model,
            list,
            hf_endpoint,
            update,
        } => cmd_pull(&model, list, hf_endpoint, update).await,
        Command::Chat {
            model,
            lm_model,
            quant,
            adapter,
            cartridge,
            system,
            temperature,
            max_tokens,
            reasoning_effort,
            api_key,
            prompt,
        } => {
            let resolved_local_model = if let Some(local_model) = lm_model {
                Some(local_model)
            } else if adapter.is_some() || cartridge.is_some() {
                if model != "qwen4-35b-a3b" {
                    Some(model.clone())
                } else if let Some(ref dir) = adapter {
                    let (base_model, _) = tensa_lm_train::read_peft_adapter_metadata(dir);
                    Some(base_model.ok_or_else(|| {
                        anyhow::anyhow!(
                            "could not infer base model from `{}`; pass `--model <preset-or-path>`",
                            dir.display()
                        )
                    })?)
                } else {
                    anyhow::bail!(
                        "--cartridge requires `--model <preset-or-path>` (or `--lm-model`)"
                    );
                }
            } else {
                None
            };
            if let Some(local_model) = resolved_local_model {
                tokio::task::spawn_blocking(move || {
                    train::run_local_lm_chat(train::LocalLmChatOptions {
                        model: local_model,
                        quant,
                        adapter,
                        cartridge,
                        system,
                        max_tokens,
                        temperature: temperature.unwrap_or(0.0),
                        prompt,
                    })
                })
                .await
                .context("local chat worker panicked")?
            } else {
                run_chat(ChatCliOptions {
                    url: cli.url,
                    model,
                    system,
                    temperature,
                    max_tokens,
                    reasoning_effort,
                    api_key: api_key.map(SecretString::from),
                    prompt,
                })
                .await
            }
        }
        Command::Route {
            model,
            router,
            quant,
            lambda,
            json,
            prompt,
        } => tokio::task::spawn_blocking(move || {
            train::run_route(&model, &router, &quant, lambda, json, &prompt)
        })
        .await
        .context("router worker panicked")?,
        Command::Tts {
            text,
            list_voices,
            model,
            voice,
            instruct,
            ref_audio,
            prompt_audio,
            prompt_text,
            speed,
            pitch,
            emo,
            emo_alpha,
            temperature,
            top_k,
            language,
            format,
            keep_alive,
            output,
        } => {
            run_tts(TtsCliOptions {
                url: cli.url,
                text,
                list_voices,
                model,
                voice,
                instruct,
                ref_audio,
                prompt_audio,
                prompt_text,
                speed,
                pitch,
                emo,
                emo_alpha,
                temperature,
                top_k,
                language,
                format,
                keep_alive,
                output,
            })
            .await
        }
        Command::Asr {
            audio,
            model,
            language,
            format,
            verbatim,
            timestamps,
            dual,
            align_text,
            keep_alive,
            output,
        } => {
            run_asr(AsrCliOptions {
                url: cli.url,
                audio,
                model,
                language,
                format,
                verbatim,
                timestamps,
                dual,
                align_text,
                keep_alive,
                output,
            })
            .await
        }
        Command::Music {
            prompt,
            preset,
            list_presets,
            lyrics,
            duration,
            bpm,
            seed,
            model,
            keep_alive,
            output,
        } => {
            run_music(MusicCliOptions {
                url: cli.url,
                prompt,
                preset,
                list_presets,
                lyrics,
                duration,
                bpm,
                seed,
                model,
                keep_alive,
                output,
            })
            .await
        }
        Command::Video {
            prompt,
            quality,
            width,
            height,
            frames,
            fps,
            steps,
            guidance_scale,
            negative_prompt,
            shift,
            seed,
            no_audio,
            image,
            last_image,
            loop_image,
            conditioning_strength,
            model,
            keep_alive,
            output,
        } => {
            run_video(VideoCliOptions {
                url: cli.url,
                prompt,
                quality,
                frames,
                fps,
                seed,
                no_audio,
                image,
                last_image,
                loop_image,
                conditioning_strength,
                width,
                height,
                steps,
                guidance_scale,
                negative_prompt,
                shift,
                model,
                keep_alive,
                output,
            })
            .await
        }
        Command::Svg {
            image,
            max_tokens,
            temperature,
            top_p,
            seed,
            model,
            keep_alive,
            output,
        } => {
            run_svg(SvgCliOptions {
                url: cli.url,
                image,
                max_tokens,
                temperature,
                top_p,
                seed,
                model,
                keep_alive,
                output,
            })
            .await
        }
        Command::Image {
            prompt,
            size,
            steps,
            seed,
            loras,
            model,
            keep_alive,
            output,
        } => {
            run_image(ImageCliOptions {
                url: cli.url,
                prompt,
                size,
                steps,
                seed,
                loras,
                model,
                keep_alive,
                output,
            })
            .await
        }
        Command::Studio { bin, api_key } => {
            cmd_studio(&cli.url, bin.as_deref(), api_key.as_deref()).await
        }
        Command::Realtime {
            wav,
            prompt,
            system,
            no_think,
            max_tokens,
            keep_alive,
        } => {
            run_realtime(RealtimeCliOptions {
                url: cli.url,
                wav,
                prompt,
                system,
                enable_thinking: !no_think,
                max_tokens,
                keep_alive,
            })
            .await
        }
        Command::Decide {
            state,
            images,
            nouls,
            choices,
            scores,
            json_file,
            model,
            keep_alive,
            raw,
        } => {
            run_decide(DecideCliOptions {
                url: cli.url,
                state,
                images,
                nouls,
                choices,
                scores,
                json_file,
                model,
                keep_alive,
                json_output: raw,
            })
            .await
        }
        Command::Embed {
            inputs,
            images,
            model,
            dimensions,
            task,
            title,
            encoding_format,
            no_normalize,
            cosine,
            keep_alive,
            raw,
        } => {
            run_embed(EmbedCliOptions {
                url: cli.url,
                inputs,
                images,
                model,
                dimensions,
                task,
                title,
                encoding_format,
                no_normalize,
                cosine,
                keep_alive,
                raw,
            })
            .await
        }
        Command::Train(args) => tokio::task::spawn_blocking(move || train::run_train(args))
            .await
            .context("training worker panicked")?,
        Command::AudioVerify(args) => {
            tokio::task::spawn_blocking(move || audio_verify::run_audio_verify(args))
                .await
                .context("audio-verify worker panicked")?
        }
        #[cfg(feature = "train")]
        Command::ImportTrain {
            ir,
            weights,
            out_weights,
            device,
            optimizer,
            steps,
            lr,
            seed,
        } => {
            use tensa_server::universal_train::{
                ComputeDeviceKind, UniversalImportTrainRequest, UniversalOptimizerKind,
                run_imported_training,
            };
            let dev_kind = match device.to_ascii_lowercase().as_str() {
                "cpu" => ComputeDeviceKind::Cpu,
                "metal" => ComputeDeviceKind::Metal,
                "cuda" => ComputeDeviceKind::Cuda,
                _ => ComputeDeviceKind::Auto,
            };
            let opt_kind = match optimizer.to_ascii_lowercase().as_str() {
                "sgd" => UniversalOptimizerKind::Sgd,
                "muon" => UniversalOptimizerKind::Muon,
                "lion" => UniversalOptimizerKind::Lion,
                _ => UniversalOptimizerKind::AdamW,
            };
            let req = UniversalImportTrainRequest {
                program: None,
                ir_path: Some(ir),
                weights_path: weights,
                out_weights_path: out_weights,
                device: dev_kind,
                optimizer: opt_kind,
                steps,
                lr,
                weight_decay: 0.0,
                seed,
            };
            let report = tokio::task::spawn_blocking(move || run_imported_training(&req))
                .await
                .context("import-train worker panicked")?
                .map_err(anyhow::Error::msg)?;
            let mut out = io::stdout().lock();
            writeln!(out, "{}", serde_json::to_string_pretty(&report)?)?;
            Ok(())
        }
        Command::Data(args) => tokio::task::spawn_blocking(move || train::run_data(args))
            .await
            .context("data worker panicked")?,
        Command::Eval(args) => tokio::task::spawn_blocking(move || train::run_eval(args))
            .await
            .context("eval worker panicked")?,
        Command::Push {
            path,
            repo,
            dataset,
            private,
            message,
            hf_endpoint,
            token_env,
        } => {
            let token = hf_hub_io::require_hf_token(&token_env)?;
            let endpoint = hf_endpoint
                .or_else(|| {
                    std::env::var("HF_ENDPOINT")
                        .ok()
                        .filter(|s| !s.trim().is_empty())
                })
                .unwrap_or_else(|| hub::DEFAULT_HF_ENDPOINT.to_owned());
            let report = hf_hub_io::push_to_hf_hub(&hf_hub_io::PushHubOptions {
                source_path: path,
                repo_id: repo,
                is_dataset: dataset,
                private,
                commit_message: message,
                endpoint,
                token,
            })
            .await?;
            let mut out = io::stdout().lock();
            writeln!(
                out,
                "Pushed {} regular + {} LFS file(s) ({:.2} MiB) -> {}",
                report.regular_files,
                report.lfs_files,
                report.total_bytes as f64 / (1024.0 * 1024.0),
                report.repo_url,
            )?;
            if let Some(url) = report.commit_url {
                writeln!(out, "  commit: {url}")?;
            }
            Ok(())
        }
    }
}

/// Runs `tensa studio`: the native desktop client (`tensa-studio`), pointed at `url`.
///
/// The client is its own workspace under `apps/studio-native`; this command only
/// finds it and starts it. A missing client says how to build it.
async fn cmd_studio(url: &str, bin: Option<&Path>, api_key: Option<&str>) -> Result<()> {
    let client = find_studio_binary(bin, std::env::current_exe().ok().as_deref())
        .with_context(|| studio_missing_message(bin))?;
    let mut command = tokio::process::Command::new(&client);
    command.arg("--server").arg(url);
    if let Some(api_key) = api_key.filter(|key| !key.trim().is_empty()) {
        command.arg("--api-key").arg(api_key);
    }
    tracing::info!(client = %client.display(), server = %url, "launching Tensa Studio");
    let status = command
        .status()
        .await
        .with_context(|| format!("failed to launch {}", client.display()))?;
    if !status.success() {
        anyhow::bail!("{} exited with {status}", client.display());
    }
    Ok(())
}

/// The names the client binary goes by on this platform.
const STUDIO_BINARY_NAMES: &[&str] = &["tensa-studio", "tensa-studio.exe"];

/// Finds the `tensa-studio` client: the path given, else beside `tensa` (the
/// same install), else on `PATH`. `None` when it is nowhere.
fn find_studio_binary(explicit: Option<&Path>, current_exe: Option<&Path>) -> Option<PathBuf> {
    if let Some(path) = explicit {
        return path.is_file().then(|| path.to_path_buf());
    }
    if let Some(dir) = current_exe.and_then(Path::parent) {
        for name in STUDIO_BINARY_NAMES {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path)
        .flat_map(|dir| STUDIO_BINARY_NAMES.iter().map(move |name| dir.join(name)))
        .find(|candidate| candidate.is_file())
}

/// What to say when no client was found.
fn studio_missing_message(explicit: Option<&Path>) -> String {
    let looked_for = explicit.map_or_else(
        || "beside `tensa` and on PATH".to_owned(),
        |path| format!("at {}", path.display()),
    );
    format!(
        "tensa-studio was not found ({looked_for}).
         Build it from the source tree: `cargo build --release --manifest-path \
         apps/studio-native/Cargo.toml`
         (or `make studio-native-build`), then pass `--bin \
         apps/studio-native/target/release/tensa-studio`,
         put it beside `tensa` or on PATH, or set TENSA_STUDIO_BIN."
    )
}

fn cmd_hardware() -> Result<()> {
    let mut out = io::stdout().lock();
    writeln!(out, "tensa hardware (v{VERSION})\n")?;
    let dev = tensa::DefaultBackend::open().context("failed to open default GPU backend")?;
    let caps = dev.caps();
    let max_ws = dev.recommended_max_working_set_bytes();
    let budget = max_ws.saturating_mul(78).saturating_div(100);
    writeln!(out, "  Backend       : {}", tensa::DefaultBackend::NAME)?;
    writeln!(out, "  Device        : {}", dev.device_name())?;
    if let Some(tier) = caps.metal_tier {
        writeln!(out, "  Metal tier    : {}", tier.as_str())?;
    }
    if let Some((maj, min)) = caps.compute_capability {
        writeln!(
            out,
            "  CUDA SM       : {maj}.{min} ({} SMs)",
            caps.compute_units
        )?;
    }
    writeln!(
        out,
        "  Features      : native_bf16={} matrix_units={} wide_gpu={}",
        caps.has_native_bf16, caps.has_matrix_units, caps.is_wide_gpu
    )?;
    writeln!(
        out,
        "  Working set   : {:.1} GiB (default 78% budget: {:.1} GiB)",
        max_ws as f64 / GIB as f64,
        budget as f64 / GIB as f64
    )?;
    writeln!(
        out,
        "  Allocated now : {:.2} MiB",
        dev.current_allocated_bytes() as f64 / (1024.0 * 1024.0)
    )?;
    writeln!(
        out,
        "  Studio UI     : embedded={}",
        web::embedded_web_router().is_some()
    )?;
    Ok(())
}

async fn cmd_pull(
    model: &str,
    list: bool,
    hf_endpoint: Option<String>,
    update: bool,
) -> Result<()> {
    if list {
        let mut out = io::stdout().lock();
        writeln!(
            out,
            "{:<14} {:<10} {:<42} DESCRIPTION",
            "PRESET", "SIZE", "REPO"
        )?;
        for preset in hub::MODEL_PRESETS {
            writeln!(
                out,
                "{:<14} {:<10} {:<42} {}",
                preset.name, preset.approx_size, preset.repo_id, preset.description
            )?;
        }
        return Ok(());
    }
    let mut hub_opts = HubOptions::from_env(hf_endpoint, false);
    hub_opts.check_updates = update;
    let resolved = resolve_or_download_model(model, None, None, &hub_opts).await?;
    let mut out = io::stdout().lock();
    let source_kind = if resolved.from_cache {
        "cached"
    } else {
        "downloaded"
    };
    writeln!(
        out,
        "Model ready ({}, {source_kind}):",
        resolved.source_label
    )?;
    writeln!(out, "  model_dir : {}", resolved.model_dir.display())?;
    if let Some(ref tok) = resolved.tokenizer_path {
        writeln!(out, "  tokenizer : {}", tok.display())?;
    }
    if let Some(ref tmpl) = resolved.chat_template_path {
        writeln!(out, "  template  : {}", tmpl.display())?;
    }
    Ok(())
}

async fn cmd_serve(args: ServeArgs) -> Result<()> {
    #[cfg(feature = "decide")]
    for raw in &args.decider_adapters {
        tensa_server::decide::parse_decider_adapter_spec(raw).map_err(anyhow::Error::msg)?;
    }

    let backend =
        Arc::new(tensa::DefaultBackend::open().context("failed to initialize shared GPU backend")?);
    let driver = Arc::new(BackendMemoryDriver::new(Arc::clone(&backend)));
    let models = ModelManager::new(
        driver,
        RuntimeConfig {
            memory_budget_bytes: args.memory_budget_gib.map(|g| g.saturating_mul(GIB)),
            default_keep_alive: Duration::from_secs(args.keep_alive_s),
            ..RuntimeConfig::default()
        },
    );

    let resolved_data_dir = args.data_dir.unwrap_or_else(default_data_dir);
    let jobs = JobManager::new();
    let artifacts = ArtifactStore::open(&resolved_data_dir).with_context(|| {
        format!(
            "failed to open artifact store at {}",
            resolved_data_dir.display()
        )
    })?;

    let mut server_state = TensaServerState::new(models.clone(), jobs, artifacts, VERSION);
    let registry = plugins::build_default_registry(
        Arc::clone(&backend),
        plugins::ModelServeOptions {
            bind: args.bind,
            config: args.config,
            qwen4_model_dir: args.qwen4_model_dir,
            tokenizer: args.tokenizer,
            qwen4_model_id: args.qwen4_model_id,
            dense_bits: args.dense_bits,
            qwen4_paged_kv: args.qwen4_paged_kv,
            qwen4_paged_kv_threshold: args.qwen4_paged_kv_threshold,
            qwen4_kv_hot_tokens: args.qwen4_kv_hot_tokens,
            qwen4_kv_spill_dir: args.qwen4_kv_spill_dir,
            qwen4_kv_snapshot_dir: args.qwen4_kv_snapshot_dir,
            dflash2_dir: args.dflash2_dir,
            dflash2_format: args.dflash2_format,
            ple_disk: args.ple_disk,
            gemma4_model_dir: args.gemma4_model_dir,
            gemma4_model_id: args.gemma4_model_id,
            gemma4_quant: args.gemma4_quant,
            gemma4_no_vision: args.gemma4_no_vision,
            asr_model_dir: args.asr_model_dir,
            asr_model_id: args.asr_model_id,
            asr_lora: args.asr_lora,
            tts_model: args.tts_model,
            tts_model_id: args.tts_model_id,
            tts_lora: args.tts_lora,
            indextts_model_dir: args.indextts_model_dir,
            indextts_model_id: args.indextts_model_id,
            music_model_dir: args.music_model_dir,
            music_model_id: args.music_model_id,
            video_model_dir: args.video_model_dir,
            video_model_id: args.video_model_id,
            wan_model_dir: args.wan_model_dir,
            wan_model_id: args.wan_model_id,
            image_model_dir: args.image_model_dir,
            image_model_id: args.image_model_id,
            svg_model_dir: args.svg_model_dir,
            svg_model_id: args.svg_model_id,
            svg_precision: args.svg_precision,
            fish_atd_model_dir: args.fish_atd_model_dir,
            fish_thinker_model_dir: args.fish_thinker_model_dir,
            decider_model_dir: args.decider_model_dir,
            decider_model_id: args.decider_model_id,
            decider_adapters: args.decider_adapters,
            embed_model_dir: args.embed_model_dir,
            embed_model_id: args.embed_model_id,
            embed_no_vision: args.embed_no_vision,
        },
    )
    .await;

    #[cfg(feature = "train")]
    if let Some(ref lm_spec) = args.lm_model {
        let lm_dir = train::resolve_causal_lm_dir(lm_spec)?;
        let lm_quant = train::parse_lm_quant(&args.lm_quant, 64)?;
        let parse_named_dirs = |specs: &[String], flag: &str| -> Result<Vec<(String, PathBuf)>> {
            let mut out = Vec::with_capacity(specs.len());
            for raw in specs {
                let (name, path) = raw
                    .split_once('=')
                    .with_context(|| format!("invalid {flag} `{raw}`: expected `NAME=PATH`"))?;
                out.push((name.trim().to_owned(), PathBuf::from(path.trim())));
            }
            Ok(out)
        };
        let lm_cfg = tensa_server::causal_lm::CausalLmServiceConfig {
            model_id: args.lm_model_id.clone().unwrap_or_else(|| lm_spec.clone()),
            model_dir: lm_dir,
            quant: lm_quant,
            adapters: parse_named_dirs(&args.lm_adapters, "--lm-adapter")?,
            cartridges: parse_named_dirs(&args.lm_cartridges, "--lm-cartridge")?,
            routers: parse_named_dirs(&args.lm_routers, "--lm-router")?,
            allowed_artifact_root: None,
        };
        let lm_svc = tensa_server::causal_lm::CausalLmService::spawn(Arc::clone(&backend), lm_cfg)
            .map_err(anyhow::Error::msg)?;
        tracing::info!(model = %lm_svc.model_id(), "registered Causal LM inference & router service");
        server_state = server_state.with_causal_lm(lm_svc);
    }
    #[cfg(not(feature = "train"))]
    if args.lm_model.is_some() {
        anyhow::bail!("`--lm-model` requires building `tensa-cli` with the `train` feature");
    }

    let applied = {
        let mut ctx = PluginContext {
            models: &models,
            server_state: &mut server_state,
            data_dir: &resolved_data_dir,
            default_keep_alive_s: args.keep_alive_s,
        };
        registry
            .register_all(&mut ctx)
            .map_err(anyhow::Error::msg)?
    };

    if args.preload {
        for model_id in &applied.preload_models {
            tracing::info!(model = %model_id, "pre-loading model on startup");
            models
                .preload(
                    model_id,
                    tensa_runtime::AcquireOptions {
                        keep_alive: Some(Duration::from_secs(args.keep_alive_s)),
                        pin: false,
                    },
                )
                .await
                .with_context(|| format!("failed to pre-load model `{model_id}`"))?;
        }
    }

    let watchdog = models.spawn_watchdog();

    let studio_fallback = if let Some(dir) = args.studio_dir {
        if tokio::fs::try_exists(dir.join("index.html"))
            .await
            .unwrap_or(false)
        {
            tracing::info!(dir = %dir.display(), "serving Tensa Studio UI from disk");
            let index = dir.join("index.html");
            Some(
                axum::Router::new()
                    .fallback_service(ServeDir::new(dir).fallback(ServeFile::new(index))),
            )
        } else {
            web::embedded_web_router()
        }
    } else if let Some(embedded) = web::embedded_web_router() {
        tracing::info!("serving embedded Tensa Studio UI");
        Some(embedded)
    } else if tokio::fs::try_exists(PathBuf::from("apps/studio/dist/index.html"))
        .await
        .unwrap_or(false)
    {
        tracing::info!("serving Tensa Studio UI from apps/studio/dist");
        Some(
            axum::Router::new().fallback_service(
                ServeDir::new("apps/studio/dist")
                    .fallback(ServeFile::new("apps/studio/dist/index.html")),
            ),
        )
    } else {
        None
    };

    let shutdown = server_state.shutdown_signal();
    let router =
        build_unified_router_with_extensions(server_state, applied.extensions, studio_fallback);

    let model_summary = models
        .list_models()
        .into_iter()
        .map(|m| m.descriptor.id)
        .collect::<Vec<_>>()
        .join(",");

    let open_browser_task = if args.open {
        Some(spawn_open_browser_when_ready(args.bind))
    } else {
        None
    };

    let result = tensa_server::serve_with_shutdown(
        router,
        args.bind,
        args.uds,
        applied.advertised_capabilities,
        model_summary,
        shutdown,
    )
    .await;
    if let Some(task) = open_browser_task {
        task.abort();
    }
    let _ = tokio::time::timeout(Duration::from_secs(2), watchdog.stop()).await;
    let _ = tokio::time::timeout(Duration::from_secs(3), models.unload_all_idle()).await;
    result.context("tensa server exited with error")
}

async fn cmd_ps(url: &str) -> Result<()> {
    let client = TensaClient::new(url)?;
    let status = client.status().await?;
    let models = client.models().await?;
    let mut out = io::stdout().lock();
    writeln!(
        out,
        "GPU: {} ({})  Allocated: {:.2} GiB / Budget: {:.1} GiB  Loaded: {}/{}",
        status.device_name,
        status.backend,
        status.device_allocated_bytes as f64 / GIB as f64,
        status.memory_budget_bytes as f64 / GIB as f64,
        status.loaded_models,
        status.registered_models
    )?;
    writeln!(
        out,
        "\n{:<28} {:<10} {:>10} {:>7} {:>6} {:>10}",
        "MODEL", "STATE", "MEMORY", "LEASES", "PIN", "IDLE"
    )?;
    for m in models {
        let mem = format!("{:.2} GiB", m.allocated_bytes as f64 / GIB as f64);
        let idle = m
            .idle_seconds
            .map_or_else(|| "-".to_owned(), |s| format!("{s}s"));
        writeln!(
            out,
            "{:<28} {:<10} {:>10} {:>7} {:>6} {:>10}",
            m.descriptor.id,
            format!("{:?}", m.state),
            mem,
            m.active_leases,
            if m.pinned { "yes" } else { "no" },
            idle
        )?;
    }
    Ok(())
}

async fn cmd_models(url: &str) -> Result<()> {
    let client = TensaClient::new(url)?;
    let models = client.models().await?;
    let mut out = io::stdout().lock();
    writeln!(
        out,
        "{:<28} {:<16} {:<18} {:<10}",
        "MODEL", "FAMILY", "CAPABILITIES", "STATE"
    )?;
    for m in models {
        let caps = m
            .descriptor
            .capabilities
            .iter()
            .map(|c| c.as_str())
            .collect::<Vec<_>>()
            .join(",");
        writeln!(
            out,
            "{:<28} {:<16} {:<18} {:?}",
            m.descriptor.id, m.descriptor.family, caps, m.state
        )?;
    }
    Ok(())
}

async fn cmd_load(url: &str, model_id: &str, pin: bool, keep_alive_s: Option<u64>) -> Result<()> {
    let client = TensaClient::new(url)?;
    let snap = client.load_model(model_id, pin, keep_alive_s).await?;
    let mut out = io::stdout().lock();
    writeln!(
        out,
        "Loaded `{}` ({:?}, {:.2} GiB, pinned={})",
        snap.descriptor.id,
        snap.state,
        snap.allocated_bytes as f64 / GIB as f64,
        snap.pinned
    )?;
    Ok(())
}

async fn cmd_unload(url: &str, model_id: Option<&str>, all: bool) -> Result<()> {
    let client = TensaClient::new(url)?;
    let val = client.unload_model(model_id, all).await?;
    let mut out = io::stdout().lock();
    writeln!(out, "{}", serde_json::to_string_pretty(&val)?)?;
    Ok(())
}

async fn cmd_jobs(url: &str, cancel: Option<&str>) -> Result<()> {
    let client = TensaClient::new(url)?;
    let mut out = io::stdout().lock();
    if let Some(id) = cancel {
        let rec = client.cancel_job(id).await?;
        writeln!(out, "Cancelled job {} ({:?})", rec.id, rec.state)?;
        return Ok(());
    }
    let jobs = client.jobs().await?;
    writeln!(
        out,
        "{:<38} {:<10} {:<16} {:>7} STAGE",
        "JOB ID", "CAP", "STATE", "PROG"
    )?;
    for j in jobs {
        writeln!(
            out,
            "{:<38} {:<10} {:<16} {:>6.0}% {}",
            j.id,
            j.capability.as_str(),
            format!("{:?}", j.state),
            j.progress * 100.0,
            j.stage
        )?;
    }
    Ok(())
}

fn default_data_dir() -> PathBuf {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_owned());
    PathBuf::from(home)
        .join("Library")
        .join("Application Support")
        .join("tensa")
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;

    fn workspace_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .expect("apps/cli sits two levels below workspace root")
            .to_path_buf()
    }

    /// Splits a shell command line into argv tokens, stopping at unquoted `#` comments.
    fn split_shell_command(line: &str) -> Vec<String> {
        let mut args = Vec::new();
        let mut current = String::new();
        let mut in_single = false;
        let mut in_double = false;
        let mut chars = line.chars().peekable();

        while let Some(ch) = chars.next() {
            if in_single {
                if ch == '\'' {
                    in_single = false;
                } else {
                    current.push(ch);
                }
            } else if in_double {
                if ch == '"' {
                    in_double = false;
                } else if ch == '\\' {
                    if let Some(next) = chars.next() {
                        current.push(next);
                    }
                } else {
                    current.push(ch);
                }
            } else {
                match ch {
                    '#' if current.is_empty() => break,
                    '\'' => in_single = true,
                    '"' => in_double = true,
                    c if c.is_whitespace() => {
                        if !current.is_empty() {
                            args.push(std::mem::take(&mut current));
                        }
                    }
                    c => current.push(c),
                }
            }
        }
        if !current.is_empty() {
            args.push(current);
        }
        args
    }

    /// Extracts every documented `tensa ...` invocation from Markdown fenced bash blocks or
    /// HTML/JavaScript code blocks across the README, guides, and GitHub Pages site.
    fn extract_tensa_commands(content: &str) -> Vec<(usize, Vec<String>)> {
        let lines: Vec<&str> = content.lines().collect();
        let mut out = Vec::new();
        let mut idx = 0usize;

        while idx < lines.len() {
            let line_no = idx + 1;
            let trimmed = lines[idx].trim();
            let stripped_html = trimmed
                .strip_prefix("<pre><code>")
                .or_else(|| trimmed.strip_prefix("<pre><code class=\"mono\">"))
                .unwrap_or(trimmed);
            let candidate = stripped_html
                .strip_prefix("$ ")
                .unwrap_or(stripped_html)
                .trim_start_matches('`');
            let rest = candidate
                .strip_prefix("tensa ")
                .or_else(|| candidate.strip_prefix("./target/release/tensa "));
            let Some(rest) = rest else {
                idx += 1;
                continue;
            };
            // Skip prose lines or HTML lines that only mention `tensa ` inside text
            // (including Markdown prose starting with an inline code span like `` `tensa serve`
            // exposes ... ``).
            if rest.starts_with("is ")
                || rest.starts_with("unifies ")
                || rest.starts_with("boots ")
                || rest.starts_with("shares ")
                || rest.starts_with("reaches ")
                || rest.starts_with("runs ")
                || rest.starts_with("将")
                || rest.starts_with("冷启动")
                || rest.starts_with("原生")
                || rest.contains("</div>")
                || rest.contains("</p>")
                || rest.contains("</td>")
                || (stripped_html.starts_with('`')
                    && !stripped_html.ends_with("`,")
                    && rest.contains('`'))
            {
                idx += 1;
                continue;
            }

            let mut joined = rest
                .trim_end_matches("</code></pre>")
                .trim_end_matches("`,")
                .to_owned();
            while joined.trim_end().ends_with('\\') && idx + 1 < lines.len() {
                let without_slash = joined.trim_end().trim_end_matches('\\').trim_end();
                joined = without_slash.to_owned();
                idx += 1;
                let cont = lines[idx]
                    .trim()
                    .trim_end_matches("</code></pre>")
                    .trim_end_matches("`,");
                if !cont.is_empty() {
                    joined.push(' ');
                    joined.push_str(cont);
                }
            }

            // Decode minimal HTML entities that can appear inside `<pre><code>` blocks.
            let decoded = joined
                .replace("&quot;", "\"")
                .replace("&#39;", "'")
                .replace("&amp;", "&");
            let mut argv = vec!["tensa".to_owned()];
            argv.extend(split_shell_command(&decoded));
            if argv.len() >= 2 {
                out.push((line_no, argv));
            }
            idx += 1;
        }
        out
    }

    #[test]
    fn test_should_default_to_warn_logging_for_non_serve_commands() {
        assert_eq!(default_log_filter(false, false), "warn");
        assert_eq!(default_log_filter(false, true), "info");
        assert_eq!(default_log_filter(true, false), "info");
        assert_eq!(default_log_filter(true, true), "info");
    }

    #[test]
    fn test_should_parse_serve_open_and_verbose_flags() {
        let cli = Cli::try_parse_from(["tensa", "serve", "--open"]).expect("serve --open parses");
        assert!(!cli.verbose);
        match cli.command {
            Command::Serve(args) => {
                assert!(args.open);
                assert_eq!(args.bind.to_string(), "127.0.0.1:8420");
            }
            other => panic!("expected Serve, got {other:?}"),
        }

        let hw = Cli::try_parse_from(["tensa", "--verbose", "hardware"]).expect("--verbose parses");
        assert!(hw.verbose);
        assert!(matches!(hw.command, Command::Hardware));
    }

    #[test]
    fn test_should_parse_the_studio_subcommand() {
        let cli = Cli::try_parse_from(["tensa", "studio", "--bin", "/tmp/tensa-studio"])
            .expect("tensa studio parses");
        match cli.command {
            Command::Studio { bin, api_key } => {
                assert_eq!(bin.as_deref(), Some(Path::new("/tmp/tensa-studio")));
                assert!(api_key.is_none());
            }
            other => panic!("expected Studio, got {other:?}"),
        }
        let cli = Cli::try_parse_from([
            "tensa",
            "--url",
            "http://127.0.0.1:9999",
            "studio",
            "--api-key",
            "secret",
        ])
        .expect("tensa studio --api-key parses");
        assert_eq!(cli.url, "http://127.0.0.1:9999");
        assert!(
            matches!(cli.command, Command::Studio { api_key: Some(key), .. } if key == "secret")
        );
    }

    #[tokio::test]
    async fn test_should_find_the_studio_client_beside_tensa_or_at_the_path_given() {
        let dir = std::env::temp_dir().join(format!("tensa-studio-lookup-{}", std::process::id()));
        tokio::fs::create_dir_all(&dir).await.expect("temp dir");
        let client = dir.join("tensa-studio");
        tokio::fs::write(&client, b"#!/bin/sh\n")
            .await
            .expect("temp client");
        // Given explicitly, it is found; a name that is not there is not.
        assert_eq!(
            find_studio_binary(Some(&client), None),
            Some(client.clone())
        );
        assert_eq!(find_studio_binary(Some(&dir.join("missing")), None), None);
        // Beside `tensa`: the same directory as the running executable.
        let tensa = dir.join("tensa");
        assert_eq!(
            find_studio_binary(None, Some(tensa.as_path())),
            Some(client.clone())
        );
        // Nothing beside `tensa` and nothing on PATH: not found.
        let empty = dir.join("empty");
        tokio::fs::create_dir_all(&empty).await.expect("empty dir");
        let nowhere = empty.join("tensa");
        assert_eq!(find_studio_binary(None, Some(nowhere.as_path())), None);
        assert!(studio_missing_message(None).contains("studio-native"));
    }

    #[test]
    fn test_should_format_browser_url_for_unspecified_bind_addresses() {
        let v4_any: SocketAddr = "0.0.0.0:8420".parse().expect("valid v4");
        assert_eq!(browser_url_for_bind(v4_any), "http://127.0.0.1:8420");
        let v4_local: SocketAddr = "127.0.0.1:9000".parse().expect("valid v4");
        assert_eq!(browser_url_for_bind(v4_local), "http://127.0.0.1:9000");
        let v6_any: SocketAddr = "[::]:8420".parse().expect("valid v6");
        assert_eq!(browser_url_for_bind(v6_any), "http://[::1]:8420");
    }

    #[tokio::test]
    async fn test_should_parse_all_documented_tensa_cli_commands() {
        let root = workspace_root();
        let doc_files = [
            "README.md",
            "README.zh-CN.md",
            "docs/guides/inference.md",
            "docs/guides/training.md",
            "docs/guides/architecture.md",
            "docs/index.html",
            "docs/inference.html",
            "docs/training.html",
            "docs/api.html",
        ];
        let mut total_checked = 0usize;

        for rel in doc_files {
            let path = root.join(rel);
            let content = tokio::fs::read_to_string(&path)
                .await
                .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
            let commands = extract_tensa_commands(&content);
            assert!(
                !commands.is_empty(),
                "expected at least one documented `tensa` command in {rel}"
            );
            for (line_no, argv) in commands {
                if let Err(err) = Cli::try_parse_from(&argv) {
                    panic!(
                        "stale or invalid CLI command in {rel}:{line_no}: {:?}\n{err}",
                        argv
                    );
                }
                total_checked += 1;
            }
        }

        assert!(
            total_checked >= 50,
            "expected >= 50 documented CLI commands to be validated, got {total_checked}"
        );
    }

    #[tokio::test]
    async fn test_should_keep_docs_free_of_stale_ports_targets_and_routes() {
        let root = workspace_root();
        let doc_files = [
            "README.md",
            "README.zh-CN.md",
            "docs/guides/inference.md",
            "docs/guides/training.md",
            "docs/guides/benchmarks.md",
            "docs/guides/architecture.md",
            "docs/index.html",
            "docs/inference.html",
            "docs/training.html",
            "docs/api.html",
        ];
        let forbidden = [
            "127.0.0.1:8080",
            "make studio-build",
            "/v1/video/generations",
            "/v1/models/{id}/load",
            "/v1/models/{id}/unload",
            "/v1/models/{id}/{load,unload}",
            "/v1/system/status",
        ];

        for rel in doc_files {
            let path = root.join(rel);
            let content = tokio::fs::read_to_string(&path)
                .await
                .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
            for pattern in forbidden {
                assert!(
                    !content.contains(pattern),
                    "found stale reference `{pattern}` in {rel}"
                );
            }
        }
    }
}

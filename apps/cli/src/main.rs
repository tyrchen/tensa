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
mod batch_infer;
mod chat;
mod client;
mod daemon_guard;
mod hf_hub_io;
mod hub;
mod plugins;
mod train;
mod train_ops;

use std::{
    io::{self, Write},
    net::SocketAddr,
    path::PathBuf,
    time::Duration,
};

use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand};
use secrecy::SecretString;
use tensa_core::Backend;
use tensa_server::host::{RuntimeConfig, TensaHost};

use crate::{
    audio::{
        AsrCliOptions, DecideCliOptions, EmbedCliOptions, ImageCliOptions, MusicCliOptions,
        RealtimeCliOptions, SvgCliOptions, TtsCliOptions, VideoCliOptions, run_asr, run_decide,
        run_embed, run_image, run_music, run_realtime, run_svg, run_tts, run_video,
    },
    chat::{ChatCliOptions, run_chat},
    client::TensaClient,
    daemon_guard::{
        DaemonGuardPolicy, DaemonTarget, ensure_no_duplicate_serve_in, estimate_local_model_bytes,
        guard_local_gpu_load, resolve_daemon_target,
    },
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

    /// Automatically unload idle models on a running local `tensa serve` daemon before a direct
    /// local GPU load when available memory is insufficient (`clade:RFC-169`).
    #[arg(long, env = "TENSA_EVICT_DAEMON", global = true)]
    evict_daemon: bool,

    /// Unconditionally forbid direct local GPU loads whenever a local `tensa serve` daemon is
    /// already running (`clade:RFC-169`).
    #[arg(long, env = "TENSA_FORBID_LOCAL_WITH_DAEMON", global = true)]
    strict_no_local: bool,

    #[command(subcommand)]
    command: Command,
}

impl ServeArgs {
    pub(crate) fn resolved_bind(&self) -> SocketAddr {
        if let Some(addr) = self.bind {
            return addr;
        }
        let ip = self
            .host
            .unwrap_or(std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST));
        let port = self.port.unwrap_or(8420);
        SocketAddr::new(ip, port)
    }
}

#[derive(Debug, Args)]
struct ServeArgs {
    /// Bind address (`host:port`). Conflicts with `--host` / `--port`.
    #[arg(long, conflicts_with_all = ["host", "port"])]
    bind: Option<SocketAddr>,
    /// Bind host address (alternative to `--bind`; defaults to `127.0.0.1`).
    #[arg(long)]
    host: Option<std::net::IpAddr>,
    /// Bind port (alternative to `--bind`; defaults to `8420`).
    #[arg(long)]
    port: Option<u16>,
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
    /// Optional Unix Domain Socket path for zero-port local CLI access (defaults to
    /// `~/.tensa/daemon.sock` unless `--no-uds` is set).
    #[arg(long)]
    uds: Option<PathBuf>,
    /// Disable the default local Unix Domain Socket listener.
    #[arg(long)]
    no_uds: bool,
    /// Allow launching a second `tensa serve` daemon alongside an already-running local instance.
    #[arg(long)]
    allow_multiple: bool,
    /// Optional Studio static frontend directory (falls back to embedded Studio UI).
    #[arg(long)]
    studio_dir: Option<PathBuf>,
    #[command(flatten)]
    llm: ServeLlmArgs,
    #[command(flatten)]
    media: ServeMediaArgs,
    #[command(flatten)]
    extra: ServeExtraArgs,
}

#[derive(Debug, Args)]
struct ServeLlmArgs {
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
    /// Optional local Inkling-2 (`inkling2_loop`) checkpoint directory (auto-detects cached
    /// `thinkingmachines/Inkling-2-Mini` snapshot when omitted).
    #[arg(long, env = "INKLING2_MODEL_DIR")]
    inkling2_model_dir: Option<PathBuf>,
    /// Model ID exposed in `/v1/models` and `/v1/runtime/models` for Inkling-2.
    #[arg(long, default_value = "inkling2")]
    inkling2_model_id: String,
    /// Full-attention KV cache bit-width for Inkling-2 (`16`/`bf16` or `4`/`rotq4`; default `16`).
    #[arg(long, default_value = "16")]
    inkling2_kv_bits: String,
    /// Maximum logical context window allocated for Inkling-2 KV cache (default `32768`).
    #[arg(long, default_value_t = 32_768)]
    inkling2_max_context: usize,
    /// Optional open-source Block-Hadamard 2-bit/ternary + EoRA MoE requantization for Inkling-2
    /// (`off`, `q2-compact`, `q2-eora32`, or `ternary-eora32`; default `off`).
    #[arg(long, default_value = "off", env = "INKLING2_REQUANT")]
    inkling2_requant: String,
    /// Disable native 3-layer MTP speculative decoding for Inkling-2 even if `mtp.safetensors` is
    /// present.
    #[arg(long)]
    inkling2_no_mtp: bool,
    /// Disable Inkling-2 multimodal vision tower loading (text-only mode, saves vision VRAM).
    #[arg(long)]
    inkling2_no_vision: bool,
    /// Optional local Nemotron-H (`nemotron_h`, e.g. Cascade-3-30B-A3B) checkpoint directory
    /// (auto-detects cached HF snapshots when omitted).
    #[arg(long, env = "NEMOTRON_MODEL_DIR")]
    nemotron_model_dir: Option<PathBuf>,
    /// Model ID exposed in `/v1/models` and `/v1/runtime/models` for Nemotron-H.
    #[arg(long, default_value = "nemotron")]
    nemotron_model_id: String,
    /// Attention KV cache bit-width for Nemotron-H (`16`/`bf16` or `4`/`rotq4`; default `16`).
    #[arg(long, default_value = "16")]
    nemotron_kv_bits: String,
    /// Maximum logical context window allocated for Nemotron-H KV cache (default `32768`).
    #[arg(long, default_value_t = 32_768)]
    nemotron_max_context: usize,
    /// Bounded LRU prefix snapshot slots for Nemotron-H (`0` disables prefix caching; default
    /// `4`).
    #[arg(long, default_value_t = 4)]
    nemotron_prefix_slots: usize,
}

#[derive(Debug, Args)]
struct ServeMediaArgs {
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
    /// Optional Fun-CosyVoice 3.0 local checkpoint directory (auto-detects local HF cache).
    #[arg(long, env = "COSYVOICE3_MODEL_DIR")]
    cosyvoice3_model_dir: Option<PathBuf>,
    /// Model ID exposed in `/v1/runtime/models` for Fun-CosyVoice 3.0.
    #[arg(long, default_value = "cosyvoice3")]
    cosyvoice3_model_id: String,
    /// Optional override for the TTS Talker model ID used by `WS /v1/realtime`
    /// (supports both `cosyvoice3` and `voxcpm2-*`).
    #[arg(long, env = "REALTIME_TTS_MODEL_ID")]
    realtime_tts_model_id: Option<String>,
    /// Optional F5-TTS v1 Base local checkpoint directory (auto-detects local Tensa/HF caches).
    #[arg(long)]
    f5tts_model_dir: Option<PathBuf>,
    /// Optional companion Vocos24k (`charactr/vocos-mel-24khz`) checkpoint file for F5-TTS.
    #[arg(long)]
    f5tts_vocos_path: Option<PathBuf>,
    /// Optional default F5-TTS LoRA `.safetensors` adapter path.
    #[arg(long)]
    f5tts_lora: Option<PathBuf>,
    /// Model ID exposed in `/v1/runtime/models` for F5-TTS v1 Base.
    #[arg(long, default_value = "f5-tts")]
    f5tts_model_id: String,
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
    /// Optional MovieRoll local checkpoint directory (auto-detects `MOVIEROLL_MODELS_DIR` and
    /// cached `yunyangge/MovieRoll`).
    #[arg(long, env = "MOVIEROLL_MODELS_DIR")]
    movieroll_model_dir: Option<PathBuf>,
    /// Model ID exposed for explicit `--movieroll-model-dir`.
    #[arg(long, default_value = "movieroll-t2v-int8")]
    movieroll_model_id: String,
    /// Optional shared root holding MovieRoll's `vae/` and `text_encoder/` artifacts.
    #[arg(long, env = "MOVIEROLL_SHARED_ROOT")]
    movieroll_shared_root: Option<PathBuf>,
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
}

#[derive(Debug, Args)]
struct ServeExtraArgs {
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
    /// Optional local `Qwen3-Reranker` checkpoint directory (auto-detects cached
    /// `Qwen/Qwen3-Reranker-0.6B`).
    #[arg(long, env = "RERANK_MODEL_DIR")]
    rerank_model_dir: Option<PathBuf>,
    /// Model ID exposed for `Qwen3-Reranker` on `POST /v1/rerank`.
    #[arg(long, default_value = "qwen3-reranker")]
    rerank_model_id: String,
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
}

#[derive(Debug, Args)]
struct ChatArgs {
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
}

#[derive(Debug, Args)]
struct TtsArgs {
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
}

#[derive(Debug, Args)]
struct AsrArgs {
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
}

#[derive(Debug, Args)]
struct MusicArgs {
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
}

#[derive(Debug, Args)]
struct VideoArgs {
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
    /// Number of pixel video frames (`8*k+1` for LTX-2.5; `4*k+1` for Wan 2.2; `16*k+1` for
    /// MovieRoll).
    #[arg(long, default_value_t = 49)]
    frames: usize,
    /// Output frame rate in Hz (defaults to model native: 24 for LTX/Wan 5B, 16 for MovieRoll/Wan
    /// A14B).
    #[arg(long)]
    fps: Option<f32>,
    /// Optional repeatable multi-event prompts for MovieRoll long-form scene transitions.
    #[arg(long = "event")]
    events: Vec<String>,
    /// Enable live incremental fragmented MP4 streaming during MovieRoll rollout.
    #[arg(long)]
    stream_playback: bool,
    /// Optional override for MovieRoll clean-history context noise sigma (`[0.0, 1.0)`).
    #[arg(long)]
    context_noise: Option<f32>,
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
    /// Model ID override (`movieroll-t2v-int8`, `movieroll-i2v-int8`, `wan-2.2-fp8`,
    /// `wan-2.2-5b`, `ltx-2.5`).
    #[arg(long, short)]
    model: Option<String>,
    /// Optional per-request `X-Tensa-Keep-Alive` override (e.g. `0`, `60s`, `-1`).
    #[arg(long)]
    keep_alive: Option<String>,
    /// Output MP4 file path.
    #[arg(long, short, default_value = "out.mp4")]
    output: PathBuf,
}

#[derive(Debug, Args)]
struct SvgArgs {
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
}

#[derive(Debug, Args)]
struct ImageArgs {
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
}

#[derive(Debug, Args)]
struct DecideArgs {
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
}

#[derive(Debug, Args)]
struct EmbedArgs {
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
}

#[derive(Debug, Args)]
struct RerankArgs {
    /// Model ID override (defaults to the registered reranker model on the daemon).
    #[arg(long, short)]
    model: Option<String>,
    /// Query text to score candidate documents against.
    #[arg(long, short)]
    query: String,
    /// Candidate document text to score and rank (repeatable: `--doc A --doc B`).
    #[arg(long = "doc", short = 'd', required = true)]
    docs: Vec<String>,
    /// Return only the top N highest-scoring documents.
    #[arg(long)]
    top_n: Option<usize>,
    /// Echo matched document text inside each ranked result.
    #[arg(long)]
    return_documents: bool,
    /// Optional custom task instruction overriding the default `Qwen3-Reranker` instruction.
    #[arg(long)]
    instruction: Option<String>,
    /// Optional per-request `X-Tensa-Keep-Alive` override (e.g. `0`, `60s`, `-1`).
    #[arg(long)]
    keep_alive: Option<String>,
    /// Print raw JSON response.
    #[arg(long)]
    raw: bool,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Inspect local GPU hardware, backend tier, embedded Studio UI, and default memory budget.
    Hardware,
    /// Run a zero-compile Python training or experiment script on the embedded PocketPy v2 VM.
    Run {
        /// Path to the `.py` script to execute (omit when using `-c/--code` or `--emit-stubs`).
        script: Option<PathBuf>,
        /// Inline Python snippet to execute instead of a file.
        #[arg(short = 'c', long)]
        code: Option<String>,
        /// Compute backend (`auto`, `cpu`, `metal`, or `cuda`).
        #[arg(long, default_value = "auto")]
        device: String,
        /// Additional directories authorized for both reading and writing (alias: `--write-dir`).
        #[arg(long = "allow-dir", alias = "write-dir")]
        allow_dirs: Vec<PathBuf>,
        /// Additional read-only directories (models, datasets, local `.py` modules); writes are
        /// rejected with `PermissionError`.
        #[arg(long = "read-dir")]
        read_dirs: Vec<PathBuf>,
        /// Maximum PocketPy VM heap size in MiB (`0` = unlimited).
        #[arg(long, default_value_t = 64)]
        max_heap_mb: usize,
        /// Maximum compute device VRAM / unified memory budget in MiB (`0` = unlimited).
        #[arg(long, default_value_t = 0)]
        max_vram_mb: usize,
        /// Watchdog execution timeout in milliseconds (`0` = unlimited).
        #[arg(long, default_value_t = 60_000)]
        timeout_ms: u64,
        /// Enforce strict zero-D2H host synchronization auditing (`SyncAuditMode::Error`).
        #[arg(long)]
        audit_sync: bool,
        /// Write embedded `tensa.pyi` IDE type stubs to the given path (e.g. `tensa.pyi`) and
        /// exit.
        #[arg(long, value_name = "PATH")]
        emit_stubs: Option<PathBuf>,
        /// Print post-run device & allocator telemetry summary to stderr.
        #[arg(long)]
        stats: bool,
        /// Trailing arguments passed to the Python script via `sys.argv` (after `--`).
        #[arg(last = true)]
        script_args: Vec<String>,
    },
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
    Chat(Box<ChatArgs>),
    /// High-concurrency resumable offline JSONL batch inference (PagedAttention + Continuous
    /// Batching + Radix Prefix Cache, `clade:RFC-172`).
    BatchInfer(Box<batch_infer::BatchInferArgs>),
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
    Tts(Box<TtsArgs>),
    /// Automatic speech recognition, dual filler diff, and 10 ms alignment backed by `tensa serve`.
    Asr(Box<AsrArgs>),
    /// Music generation (ACE-Music-V1-Flash) backed by `tensa serve` (`/v1/music/generations`).
    Music(Box<MusicArgs>),
    /// Video generation (LTX-2.5 audio-video or Wan 2.2 FP8 / TI2V-5B T2V+I2V) backed by
    /// `tensa serve` (`/v1/videos/generations`).
    Video(Box<VideoArgs>),
    /// Image-to-SVG vectorization (Unlimited-SVG) backed by `tensa serve` (`/v1/svg/vectorize`).
    Svg(Box<SvgArgs>),
    /// Text-to-Image generation (FLUX.1-schnell + runtime LoRA) via `/v1/images/generations`.
    Image(Box<ImageArgs>),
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
    /// Strands Decider v2 System-1 structured decision / routing / scoring (`POST /v1/decide`).
    Decide(Box<DecideArgs>),
    /// Generate dense text or multimodal (text + image) embeddings (`POST /v1/embeddings`).
    Embed(Box<EmbedArgs>),
    /// Score and rerank candidate documents against a query (`POST /v1/rerank`).
    Rerank(Box<RerankArgs>),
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
        /// Optional path to a JSONL dataset file (`tensa-data` `StatefulDataLoader`).
        #[arg(long)]
        dataset: Option<PathBuf>,
        /// Optional mini-batch size when `--dataset` is provided.
        #[arg(long)]
        batch_size: Option<usize>,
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
        /// Optional path to write a Perfetto / Chrome Trace JSON timeline (`--profile
        /// trace.json`).
        #[arg(long)]
        profile: Option<PathBuf>,
        /// Enable autograd `--detect-anomaly` to pinpoint the first `NaN`/`Inf` op and source
        /// line.
        #[arg(long, default_value_t = false)]
        detect_anomaly: bool,
    },
    /// Verify layer-by-layer forward & gradient parity of an imported PyTorch `torch.export`
    /// model against a golden PyTorch `.safetensors` reference file.
    #[cfg(feature = "train")]
    ImportVerify {
        /// Path to exported `.tensa_ir.json` graph file.
        #[arg(long)]
        ir: PathBuf,
        /// Path to `.safetensors` model weights.
        #[arg(long)]
        weights: PathBuf,
        /// Path to PyTorch golden reference `.safetensors` file.
        #[arg(long)]
        ref_pt: PathBuf,
        /// Maximum allowed elementwise absolute error.
        #[arg(long, default_value_t = 1e-3)]
        tol: f64,
        /// Target compute device (`auto`, `cpu`, `metal`, `cuda`).
        #[arg(long, default_value = "auto")]
        device: String,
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
    hf_hub_io::set_client_version(VERSION);
    let cli = Cli::parse();
    let is_serve = matches!(cli.command, Command::Serve(_));
    let default_filter = default_log_filter(is_serve, cli.verbose);
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new(default_filter)),
        )
        .init();

    let guard_policy = DaemonGuardPolicy {
        evict_daemon: cli.evict_daemon,
        strict_no_local: cli.strict_no_local,
    };
    let daemon_target = if matches!(
        cli.command,
        Command::Ps
            | Command::Models
            | Command::Load { .. }
            | Command::Unload { .. }
            | Command::Jobs { .. }
            | Command::Chat(_)
            | Command::Tts(_)
            | Command::Asr(_)
            | Command::Music(_)
            | Command::Video(_)
            | Command::Svg(_)
            | Command::Image(_)
            | Command::Realtime { .. }
            | Command::Decide(_)
            | Command::Embed(_)
    ) {
        resolve_daemon_target(&cli.url, DEFAULT_URL).await
    } else {
        DaemonTarget {
            base_url: cli.url.clone(),
            uds_path: None,
        }
    };
    let effective_url = daemon_target.base_url.clone();

    match cli.command {
        Command::Hardware => cmd_hardware(),
        Command::Run {
            script,
            code,
            device,
            allow_dirs,
            read_dirs,
            max_heap_mb,
            max_vram_mb,
            timeout_ms,
            audit_sync,
            emit_stubs,
            stats,
            script_args,
        } => {
            if !device.eq_ignore_ascii_case("cpu") {
                let floor = (max_vram_mb as u64).saturating_mul(1024 * 1024).max(GIB);
                guard_local_gpu_load("run", floor, guard_policy).await?;
            }
            cmd_run_script(
                script,
                code,
                &device,
                allow_dirs,
                read_dirs,
                max_heap_mb,
                max_vram_mb,
                timeout_ms,
                audit_sync,
                emit_stubs,
                stats,
                script_args,
            )
            .await
        }
        Command::Serve(args) => cmd_serve(*args).await,
        Command::Ps => cmd_ps(&daemon_target).await,
        Command::Models => cmd_models(&daemon_target).await,
        Command::Load {
            model_id,
            pin,
            keep_alive_s,
        } => cmd_load(&daemon_target, &model_id, pin, keep_alive_s).await,
        Command::Unload { model_id, all } => {
            cmd_unload(&daemon_target, model_id.as_deref(), all).await
        }
        Command::Jobs { cancel } => cmd_jobs(&daemon_target, cancel.as_deref()).await,
        Command::Pull {
            model,
            list,
            hf_endpoint,
            update,
        } => cmd_pull(&model, list, hf_endpoint, update).await,
        Command::Chat(args) => {
            let ChatArgs {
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
            } = *args;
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
                let est = estimate_local_model_bytes(Some(&local_model), Some(&quant), 2 * GIB);
                guard_local_gpu_load("chat --lm-model", est, guard_policy).await?;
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
                    url: effective_url,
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
        Command::BatchInfer(args) => {
            if !args.device.eq_ignore_ascii_case("cpu") {
                let est = estimate_local_model_bytes(Some(&args.model), Some(&args.dtype), 2 * GIB);
                guard_local_gpu_load("batch-infer", est, guard_policy).await?;
            }
            tokio::task::spawn_blocking(move || batch_infer::run_batch_infer(*args))
                .await
                .context("batch-infer worker panicked")?
        }
        Command::Route {
            model,
            router,
            quant,
            lambda,
            json,
            prompt,
        } => {
            let est = estimate_local_model_bytes(Some(&model), Some(&quant), GIB);
            guard_local_gpu_load("route", est, guard_policy).await?;
            tokio::task::spawn_blocking(move || {
                train::run_route(&model, &router, &quant, lambda, json, &prompt)
            })
            .await
            .context("router worker panicked")?
        }
        Command::Tts(args) => {
            let TtsArgs {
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
            } = *args;
            run_tts(TtsCliOptions {
                url: effective_url,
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
        Command::Asr(args) => {
            let AsrArgs {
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
            } = *args;
            run_asr(AsrCliOptions {
                url: effective_url,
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
        Command::Music(args) => {
            let MusicArgs {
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
            } = *args;
            run_music(MusicCliOptions {
                url: effective_url,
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
        Command::Video(args) => {
            let VideoArgs {
                prompt,
                quality,
                width,
                height,
                frames,
                fps,
                events,
                stream_playback,
                context_noise,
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
            } = *args;
            run_video(VideoCliOptions {
                url: effective_url,
                prompt,
                quality,
                frames,
                fps,
                events,
                stream_playback,
                context_noise,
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
        Command::Svg(args) => {
            let SvgArgs {
                image,
                max_tokens,
                temperature,
                top_p,
                seed,
                model,
                keep_alive,
                output,
            } = *args;
            run_svg(SvgCliOptions {
                url: effective_url,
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
        Command::Image(args) => {
            let ImageArgs {
                prompt,
                size,
                steps,
                seed,
                loras,
                model,
                keep_alive,
                output,
            } = *args;
            run_image(ImageCliOptions {
                url: effective_url,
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
        Command::Realtime {
            wav,
            prompt,
            system,
            no_think,
            max_tokens,
            keep_alive,
        } => {
            run_realtime(RealtimeCliOptions {
                url: effective_url,
                wav,
                prompt,
                system,
                enable_thinking: !no_think,
                max_tokens,
                keep_alive,
            })
            .await
        }
        Command::Decide(args) => {
            let DecideArgs {
                state,
                images,
                nouls,
                choices,
                scores,
                json_file,
                model,
                keep_alive,
                raw,
            } = *args;
            run_decide(DecideCliOptions {
                url: effective_url,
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
        Command::Embed(args) => {
            let EmbedArgs {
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
            } = *args;
            run_embed(EmbedCliOptions {
                url: effective_url,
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
        Command::Rerank(args) => cmd_rerank(&daemon_target, *args).await,
        Command::Train(args) => {
            guard_local_gpu_load("train", 2 * GIB, guard_policy).await?;
            tokio::task::spawn_blocking(move || train::run_train(args))
                .await
                .context("training worker panicked")?
        }
        Command::AudioVerify(args) => {
            guard_local_gpu_load("audio-verify", 2 * GIB, guard_policy).await?;
            tokio::task::spawn_blocking(move || audio_verify::run_audio_verify(args))
                .await
                .context("audio-verify worker panicked")?
        }
        #[cfg(feature = "train")]
        Command::ImportTrain {
            ir,
            weights,
            out_weights,
            dataset,
            batch_size,
            device,
            optimizer,
            steps,
            lr,
            seed,
            profile,
            detect_anomaly,
        } => {
            use tensa_server_builtins::universal_train::{
                ComputeDeviceKind, UniversalImportTrainRequest, UniversalOptimizerKind,
                run_imported_training,
            };
            let dev_kind = match device.to_ascii_lowercase().as_str() {
                "auto" => ComputeDeviceKind::Auto,
                "cpu" => ComputeDeviceKind::Cpu,
                "metal" => ComputeDeviceKind::Metal,
                "cuda" => ComputeDeviceKind::Cuda,
                other => anyhow::bail!(
                    "unknown --device '{other}': expected one of auto, cpu, metal, cuda"
                ),
            };
            if !matches!(dev_kind, ComputeDeviceKind::Cpu) {
                let est = estimate_local_model_bytes(
                    weights.as_ref().and_then(|p| p.to_str()),
                    None,
                    GIB,
                );
                guard_local_gpu_load("import-train", est, guard_policy).await?;
            }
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
                dataset_path: dataset,
                batch_size,
                device: dev_kind,
                optimizer: opt_kind,
                steps,
                lr,
                weight_decay: 0.0,
                seed,
                profile_path: profile,
                detect_anomaly,
            };
            let report = tokio::task::spawn_blocking(move || run_imported_training(&req))
                .await
                .context("import-train worker panicked")?
                .map_err(anyhow::Error::msg)?;
            let mut out = io::stdout().lock();
            writeln!(out, "{}", serde_json::to_string_pretty(&report)?)?;
            Ok(())
        }
        #[cfg(feature = "train")]
        Command::ImportVerify {
            ir,
            weights,
            ref_pt,
            tol,
            device,
        } => {
            use tensa_server_builtins::universal_train::{
                ComputeDeviceKind, UniversalImportVerifyRequest, run_imported_verify,
            };
            let dev_kind = match device.to_ascii_lowercase().as_str() {
                "auto" => ComputeDeviceKind::Auto,
                "cpu" => ComputeDeviceKind::Cpu,
                "metal" => ComputeDeviceKind::Metal,
                "cuda" => ComputeDeviceKind::Cuda,
                other => anyhow::bail!(
                    "unknown --device '{other}': expected one of auto, cpu, metal, cuda"
                ),
            };
            if !matches!(dev_kind, ComputeDeviceKind::Cpu) {
                let est = estimate_local_model_bytes(weights.to_str(), None, GIB);
                guard_local_gpu_load("import-verify", est, guard_policy).await?;
            }
            let req = UniversalImportVerifyRequest {
                ir_path: ir,
                weights_path: weights,
                ref_path: ref_pt,
                tol,
                device: dev_kind,
            };
            let report = tokio::task::spawn_blocking(move || run_imported_verify(&req))
                .await
                .context("import-verify worker panicked")?
                .map_err(anyhow::Error::msg)?;
            let mut out = io::stdout().lock();
            writeln!(out, "{}", serde_json::to_string_pretty(&report)?)?;
            if !report.all_passed {
                anyhow::bail!(
                    "import-verify failed: {}",
                    report.failure_summary.unwrap_or_else(|| format!(
                        "worst_max_abs_err={:.3e} > tol={:.3e}",
                        report.worst_max_abs_err, report.tolerance
                    ))
                );
            }
            Ok(())
        }
        Command::Data(args) => tokio::task::spawn_blocking(move || train::run_data(args))
            .await
            .context("data worker panicked")?,
        Command::Eval(args) => {
            guard_local_gpu_load("eval", 2 * GIB, guard_policy).await?;
            tokio::task::spawn_blocking(move || train::run_eval(args))
                .await
                .context("eval worker panicked")?
        }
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

#[allow(clippy::too_many_arguments)]
async fn cmd_run_script(
    script: Option<PathBuf>,
    code: Option<String>,
    device: &str,
    allow_dirs: Vec<PathBuf>,
    read_dirs: Vec<PathBuf>,
    max_heap_mb: usize,
    max_vram_mb: usize,
    timeout_ms: u64,
    audit_sync: bool,
    emit_stubs: Option<PathBuf>,
    stats: bool,
    script_args: Vec<String>,
) -> Result<()> {
    if let Some(stub_path) = emit_stubs {
        if script.is_some() || code.is_some() {
            anyhow::bail!("`--emit-stubs` cannot be combined with a script path or `-c/--code`");
        }
        if let Some(parent) = stub_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            tokio::fs::create_dir_all(parent).await?;
        }
        tokio::fs::write(&stub_path, tensa_script::tensa_pyi_stub()).await?;
        let mut out = io::stdout().lock();
        writeln!(out, "Wrote tensa.pyi type stubs to {}", stub_path.display())?;
        return Ok(());
    }

    let parsed_device: tensa_script::ScriptDevice =
        device.parse().map_err(|e: String| anyhow::anyhow!("{e}"))?;
    let max_heap_bytes = max_heap_mb.saturating_mul(1024 * 1024);
    let max_vram_bytes = max_vram_mb.saturating_mul(1024 * 1024);
    let mut argv = Vec::with_capacity(script_args.len() + 1);
    if let Some(ref p) = script {
        argv.push(p.display().to_string());
    } else {
        argv.push("<inline>".to_owned());
    }
    argv.extend(script_args);

    let cfg = tensa_script::ScriptConfig {
        device: parsed_device,
        max_heap_bytes,
        max_vram_bytes,
        timeout_ms,
        stream_stdout: true,
        audit_sync,
        allowed_dirs: allow_dirs,
        read_only_dirs: read_dirs,
        import_only_dirs: Vec::new(),
        argv,
    };

    tensa_script::clear_interrupt();
    let ctrl_c_task = tokio::spawn(async {
        if tokio::signal::ctrl_c().await.is_ok() {
            tensa_script::request_interrupt();
            {
                let mut err = io::stderr().lock();
                let _ = writeln!(
                    err,
                    "[tensa run] Ctrl-C received: requesting cooperative KeyboardInterrupt (press \
                     Ctrl-C again to force exit)"
                );
            }
            if tokio::signal::ctrl_c().await.is_ok() {
                std::process::exit(130);
            }
        }
    });

    let run_res = tokio::task::spawn_blocking(move || match (script, code) {
        (Some(_), Some(_)) => {
            anyhow::bail!("specify either a script path or `-c/--code`, not both");
        }
        (None, None) => {
            anyhow::bail!("provide a `.py` script path, `-c/--code '<python>'`, or `--emit-stubs`");
        }
        (Some(path), None) => Ok(tensa_script::run_file(&path, cfg)?),
        (None, Some(src)) => Ok(tensa_script::run_script(&src, "<inline>", cfg)?),
    })
    .await;
    ctrl_c_task.abort();
    tensa_script::clear_interrupt();
    let report = run_res.context("script execution task panicked")??;

    if stats {
        use std::io::Write as _;
        let mut err = std::io::stderr().lock();
        let _ = writeln!(
            err,
            "[tensa run] device={} elapsed={:.2}ms live_bytes={} peak_live_bytes={} cache_hits={} \
             cache_misses={}",
            report.device,
            report.elapsed.as_secs_f64() * 1000.0,
            report.allocator_stats.live_bytes,
            report.allocator_stats.peak_live_bytes,
            report.allocator_stats.cache_hits,
            report.allocator_stats.cache_misses,
        );
    }
    Ok(())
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
    if let Some(tel) = dev.memory_telemetry() {
        let policy = tensa_core::MemoryPolicy::default();
        let peers = tensa_core::CrossProcessMemoryGuard::default().inspect_peers();
        let safe_avail = policy.safe_available_bytes(&tel, peers.total_peer_reserved_bytes);
        writeln!(
            out,
            "  System memory : {:.2} GiB total, {:.2} GiB available, {:.2} GiB safe (pressure={})",
            tel.total_bytes as f64 / GIB as f64,
            tel.available_bytes as f64 / GIB as f64,
            safe_avail as f64 / GIB as f64,
            tel.pressure,
        )?;
        if tel.unified_memory && tel.wired_limit_bytes > 0 {
            writeln!(
                out,
                "  Wired memory  : {:.2} / {:.2} GiB (headroom: {:.2} GiB)",
                tel.wired_bytes as f64 / GIB as f64,
                tel.wired_limit_bytes as f64 / GIB as f64,
                policy.wired_headroom_bytes(&tel) as f64 / GIB as f64,
            )?;
        }
    }
    writeln!(
        out,
        "  Studio UI     : embedded={}",
        tensa_studio::embedded_router().is_some()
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
    ensure_no_duplicate_serve_in(
        &tensa_server::registry::EndpointRegistryGuard::default_dir(),
        args.allow_multiple,
    )
    .await?;
    let bind_addr = args.resolved_bind();
    let uds_path = if args.no_uds {
        None
    } else {
        args.uds
            .clone()
            .or_else(|| Some(tensa_server::registry::EndpointRegistryGuard::default_uds_path()))
    };
    let models = plugins::resolve_serve_models(&args).await?;
    let preload = plugins::resolve_serve_preload(&args);
    let studio = studio_router(args.studio_dir).await;
    let host = TensaHost::builder()
        .version(VERSION)
        .data_dir(args.data_dir.unwrap_or_else(default_data_dir))
        .runtime(RuntimeConfig {
            memory_budget_bytes: args.memory_budget_gib.map(|g| g.saturating_mul(GIB)),
            default_keep_alive: Duration::from_secs(args.keep_alive_s),
            ..RuntimeConfig::default()
        })
        .register_all(models)
        .preload(preload)
        .optional_fallback(studio)
        .serve_compatibility()
        .build()
        .await?;

    let model_summary = host
        .control()
        .models()
        .into_iter()
        .map(|m| m.descriptor.id)
        .collect::<Vec<_>>()
        .join(",");
    let browser = args.open.then(|| spawn_open_browser_when_ready(bind_addr));
    let result = tensa_server::serve_with_shutdown(
        host.router(),
        bind_addr,
        uds_path,
        host.capabilities().to_vec(),
        model_summary,
        host.shutdown_signal(),
    )
    .await;
    if let Some(task) = browser {
        task.abort();
    }
    let cleanup = host.shutdown().await;
    result.context("tensa server exited with error")?;
    cleanup.context("failed to shut down tensa host")
}

async fn studio_router(studio_dir: Option<PathBuf>) -> Option<axum::Router> {
    tensa_studio::router(studio_dir.as_deref()).await
}

async fn cmd_ps(target: &DaemonTarget) -> Result<()> {
    let client = TensaClient::new_with_uds(&target.base_url, target.uds_path.as_deref())?;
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
    if let Some(sys_avail) = status.system_available_bytes {
        writeln!(
            out,
            "System: Safe Available {:.2} GiB  Wired {:.2} GiB  Pressure: {}",
            sys_avail as f64 / GIB as f64,
            status.system_wired_bytes.unwrap_or(0) as f64 / GIB as f64,
            status.memory_pressure.as_deref().unwrap_or("unknown"),
        )?;
    }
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

async fn cmd_models(target: &DaemonTarget) -> Result<()> {
    let client = TensaClient::new_with_uds(&target.base_url, target.uds_path.as_deref())?;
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

async fn cmd_load(
    target: &DaemonTarget,
    model_id: &str,
    pin: bool,
    keep_alive_s: Option<u64>,
) -> Result<()> {
    let client = TensaClient::new_with_uds(&target.base_url, target.uds_path.as_deref())?;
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

async fn cmd_unload(target: &DaemonTarget, model_id: Option<&str>, all: bool) -> Result<()> {
    let client = TensaClient::new_with_uds(&target.base_url, target.uds_path.as_deref())?;
    let val = client.unload_model(model_id, all).await?;
    let mut out = io::stdout().lock();
    writeln!(out, "{}", serde_json::to_string_pretty(&val)?)?;
    Ok(())
}

async fn cmd_jobs(target: &DaemonTarget, cancel: Option<&str>) -> Result<()> {
    let client = TensaClient::new_with_uds(&target.base_url, target.uds_path.as_deref())?;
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

async fn cmd_rerank(target: &DaemonTarget, args: RerankArgs) -> Result<()> {
    let client = TensaClient::new_with_uds(&target.base_url, target.uds_path.as_deref())?;
    let req = client::RerankCliRequest {
        model: args.model,
        query: args.query,
        documents: args.docs.clone(),
        top_n: args.top_n,
        return_documents: args.return_documents,
        instruction: args.instruction,
    };
    let resp = client.rerank(&req, args.keep_alive.as_deref()).await?;
    let mut out = io::stdout().lock();
    if args.raw {
        writeln!(out, "{}", serde_json::to_string_pretty(&resp)?)?;
        return Ok(());
    }
    for (rank, item) in resp.results.iter().enumerate() {
        let preview = item
            .document
            .as_ref()
            .map(|d| d.text.as_str())
            .or_else(|| args.docs.get(item.index).map(String::as_str))
            .unwrap_or("");
        writeln!(
            out,
            "#{} [doc {}] score={:.4}  {}",
            rank + 1,
            item.index,
            item.relevance_score,
            preview
        )?;
    }
    writeln!(
        out,
        "\n[{}] {} result(s), {} total tokens",
        resp.model,
        resp.results.len(),
        resp.usage.total_tokens
    )?;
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
                assert_eq!(args.resolved_bind().to_string(), "127.0.0.1:8420");
            }
            other => panic!("expected Serve, got {other:?}"),
        }

        let host_port =
            Cli::try_parse_from(["tensa", "serve", "--host", "0.0.0.0", "--port", "8431"])
                .expect("serve --host --port parses");
        match host_port.command {
            Command::Serve(args) => {
                assert_eq!(args.resolved_bind().to_string(), "0.0.0.0:8431");
            }
            other => panic!("expected Serve, got {other:?}"),
        }

        assert!(
            Cli::try_parse_from([
                "tensa",
                "serve",
                "--bind",
                "127.0.0.1:8420",
                "--port",
                "8431"
            ])
            .is_err(),
            "--bind must conflict with --port"
        );

        let hw = Cli::try_parse_from(["tensa", "--verbose", "hardware"]).expect("--verbose parses");
        assert!(hw.verbose);
        assert!(matches!(hw.command, Command::Hardware));
    }

    #[test]
    fn test_should_parse_rerank_subcommand_and_serve_rerank_flags() {
        let cli = Cli::try_parse_from([
            "tensa",
            "rerank",
            "--model",
            "qwen3-reranker-0.6b",
            "--query",
            "rust gpu inference",
            "--doc",
            "python script",
            "--doc",
            "native rust metal and cuda kernels",
            "--top-n",
            "1",
            "--return-documents",
            "--instruction",
            "Find systems docs",
            "--raw",
        ])
        .expect("tensa rerank parses");
        match cli.command {
            Command::Rerank(args) => {
                assert_eq!(args.model.as_deref(), Some("qwen3-reranker-0.6b"));
                assert_eq!(args.query, "rust gpu inference");
                assert_eq!(
                    args.docs,
                    vec![
                        "python script".to_owned(),
                        "native rust metal and cuda kernels".to_owned()
                    ]
                );
                assert_eq!(args.top_n, Some(1));
                assert!(args.return_documents);
                assert_eq!(args.instruction.as_deref(), Some("Find systems docs"));
                assert!(args.raw);
            }
            other => panic!("expected Rerank, got {other:?}"),
        }

        // Missing `--doc` must fail parsing
        assert!(Cli::try_parse_from(["tensa", "rerank", "--query", "hello"]).is_err());

        // `tensa serve --rerank-model-dir` parses cleanly
        let serve = Cli::try_parse_from([
            "tensa",
            "serve",
            "--rerank-model-dir",
            "/tmp/qwen3-reranker",
            "--rerank-model-id",
            "qwen3-reranker-custom",
        ])
        .expect("serve rerank flags parse");
        match serve.command {
            Command::Serve(args) => {
                assert_eq!(
                    args.extra.rerank_model_dir,
                    Some(PathBuf::from("/tmp/qwen3-reranker"))
                );
                assert_eq!(args.extra.rerank_model_id, "qwen3-reranker-custom");
            }
            other => panic!("expected Serve, got {other:?}"),
        }
    }

    #[test]
    fn test_should_parse_run_flags_and_emit_stubs_and_trailing_args() {
        let cli = Cli::try_parse_from([
            "tensa",
            "run",
            "--device",
            "metal",
            "--read-dir",
            "./models",
            "--write-dir",
            "./runs",
            "--max-heap-mb",
            "128",
            "--max-vram-mb",
            "4096",
            "--timeout-ms",
            "15000",
            "--audit-sync",
            "--stats",
            "train.py",
            "--",
            "--lr",
            "0.001",
        ])
        .expect("tensa run parses");
        match cli.command {
            Command::Run {
                script,
                code,
                device,
                allow_dirs,
                read_dirs,
                max_heap_mb,
                max_vram_mb,
                timeout_ms,
                audit_sync,
                emit_stubs,
                stats,
                script_args,
            } => {
                assert_eq!(script, Some(PathBuf::from("train.py")));
                assert!(code.is_none());
                assert_eq!(device, "metal");
                assert_eq!(read_dirs, vec![PathBuf::from("./models")]);
                assert_eq!(allow_dirs, vec![PathBuf::from("./runs")]);
                assert_eq!(max_heap_mb, 128);
                assert_eq!(max_vram_mb, 4096);
                assert_eq!(timeout_ms, 15_000);
                assert!(audit_sync);
                assert!(emit_stubs.is_none());
                assert!(stats);
                assert_eq!(script_args, vec!["--lr".to_owned(), "0.001".to_owned()]);
            }
            other => panic!("expected Run, got {other:?}"),
        }

        let stubs = Cli::try_parse_from(["tensa", "run", "--emit-stubs", "tensa.pyi"])
            .expect("emit-stubs parses");
        match stubs.command {
            Command::Run {
                script,
                code,
                emit_stubs,
                ..
            } => {
                assert!(script.is_none());
                assert!(code.is_none());
                assert_eq!(emit_stubs, Some(PathBuf::from("tensa.pyi")));
            }
            other => panic!("expected Run, got {other:?}"),
        }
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

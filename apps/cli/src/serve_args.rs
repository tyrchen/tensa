//! CLI arguments for `tensa serve` (bind address, LLM/media/extra model wiring).
#![forbid(unsafe_code)]

use std::{net::SocketAddr, path::PathBuf};

use clap::Args;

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
pub(crate) struct ServeArgs {
    /// Bind address (`host:port`). Conflicts with `--host` / `--port`.
    #[arg(long, conflicts_with_all = ["host", "port"])]
    pub(crate) bind: Option<SocketAddr>,
    /// Bind host address (alternative to `--bind`; defaults to `127.0.0.1`).
    #[arg(long)]
    pub(crate) host: Option<std::net::IpAddr>,
    /// Bind port (alternative to `--bind`; defaults to `8420`).
    #[arg(long)]
    pub(crate) port: Option<u16>,
    /// Open Tensa Studio in the default web browser once the server is listening.
    #[arg(long)]
    pub(crate) open: bool,
    /// Explicit GPU memory budget in GiB (defaults to 78% of recommended working set).
    #[arg(long)]
    pub(crate) memory_budget_gib: Option<u64>,
    /// Default idle TTL in seconds before unpinned models are automatically unloaded.
    #[arg(long, default_value_t = 300)]
    pub(crate) keep_alive_s: u64,
    /// Pre-load registered models immediately at startup instead of waiting for first request.
    #[arg(long)]
    pub(crate) preload: bool,
    /// Local data directory for SQLite history, conversations, and generated artifacts.
    #[arg(long)]
    pub(crate) data_dir: Option<PathBuf>,
    /// Optional Unix Domain Socket path for zero-port local CLI access (defaults to
    /// `~/.tensa/daemon.sock` unless `--no-uds` is set).
    #[arg(long)]
    pub(crate) uds: Option<PathBuf>,
    /// Disable the default local Unix Domain Socket listener.
    #[arg(long)]
    pub(crate) no_uds: bool,
    /// Allow launching a second `tensa serve` daemon alongside an already-running local instance.
    #[arg(long)]
    pub(crate) allow_multiple: bool,
    /// Optional Studio static frontend directory (falls back to embedded Studio UI).
    #[arg(long)]
    pub(crate) studio_dir: Option<PathBuf>,
    #[command(flatten)]
    pub(crate) llm: ServeLlmArgs,
    #[command(flatten)]
    pub(crate) media: ServeMediaArgs,
    #[command(flatten)]
    pub(crate) extra: ServeExtraArgs,
}

#[derive(Debug, Args)]
pub(crate) struct ServeLlmArgs {
    /// Optional YAML configuration file for Qwen4 chat server parameters.
    #[arg(long)]
    pub(crate) config: Option<PathBuf>,
    /// Optional local Qwen4 checkpoint directory (auto-detects local HF cache when omitted).
    #[arg(long)]
    pub(crate) qwen4_model_dir: Option<PathBuf>,
    /// Optional explicit `tokenizer.json` path for Qwen4.
    #[arg(long)]
    pub(crate) tokenizer: Option<PathBuf>,
    /// Model ID exposed in `/v1/runtime/models` for Qwen4.
    #[arg(long, default_value = "qwen4-35b-a3b")]
    pub(crate) qwen4_model_id: String,
    /// Optional load-time bit-width override for Qwen4 dense weights (`native`, `6`, or `4`).
    /// Default (`native`) keeps lossless 8-bit dense weights; `4` enables AWQ-INT4-parity
    /// high-batch throughput (`clade:RFC-131` M1).
    #[arg(long, env = "TENSA_DENSE_BITS")]
    pub(crate) dense_bits: Option<String>,
    /// Policy for 1M-context paged Q4 + INT8 indexer + NVMe cold-page KV caching for Qwen4:
    /// `auto` (default: enables automatically above `--qwen4-paged-kv-threshold`, keeping <= 32K
    /// on lossless BF16 + continuous batching), `on` (always paged), or `off` (always contiguous).
    #[arg(long, env = "TENSA_QWEN4_PAGED_KV")]
    pub(crate) qwen4_paged_kv: Option<String>,
    /// Context length threshold (tokens) above which `--qwen4-paged-kv=auto` activates paged Q4 +
    /// NVMe KV (default: `32768`).
    #[arg(long, env = "TENSA_QWEN4_PAGED_KV_THRESHOLD")]
    pub(crate) qwen4_paged_kv_threshold: Option<u32>,
    /// Hot-pool token capacity per Qwen4 QSA layer when paged KV is active (default: `16384`).
    #[arg(long, env = "TENSA_QWEN4_KV_HOT_TOKENS")]
    pub(crate) qwen4_kv_hot_tokens: Option<u32>,
    /// Optional NVMe spill directory for Qwen4 cold KV pages (lazily created on first eviction).
    #[arg(long, env = "TENSA_QWEN4_KV_SPILL_DIR")]
    pub(crate) qwen4_kv_spill_dir: Option<PathBuf>,
    /// Optional persistent directory for named Qwen4 NVMe KV snapshots (`/v1/state/{id}/save` &
    /// `/v1/state/load`).
    #[arg(long, env = "TENSA_QWEN4_KV_SNAPSHOT_DIR")]
    pub(crate) qwen4_kv_snapshot_dir: Option<PathBuf>,
    /// Optional local DFlash2 parallel speculative draft checkpoint directory (default: off).
    #[arg(long, env = "TENSA_DFLASH2_DIR")]
    pub(crate) dflash2_dir: Option<PathBuf>,
    /// Optional DFlash2 draft weight format (`mxfp4`, `bf16`, `q4`, `q8`; default: `mxfp4`).
    #[arg(long, env = "TENSA_DFLASH2_FORMAT")]
    pub(crate) dflash2_format: Option<String>,
    /// Stream Layer-1 PLE n-gram rows on demand via `pread` instead of loading the 12.23 GiB GPU
    /// table (saves ~12.2 GiB VRAM & ~5 s cold load; default: off).
    #[arg(long, env = "TENSA_PLE_DISK")]
    pub(crate) ple_disk: bool,
    /// Optional local Gemma 4 Dense (`E2B`/`E4B`/`12B`/`31B`) checkpoint directory (auto-detects
    /// cached official HuggingFace Gemma 4 instruct snapshots when omitted).
    #[arg(long, env = "GEMMA4_MODEL_DIR")]
    pub(crate) gemma4_model_dir: Option<PathBuf>,
    /// Model ID exposed in `/v1/models` and `/v1/runtime/models` for Gemma 4.
    #[arg(long, default_value = "gemma4")]
    pub(crate) gemma4_model_id: String,
    /// Weight quantization for Gemma 4 (`bf16`, `q8`, or `q4`; default: `bf16`).
    #[arg(long, default_value = "bf16")]
    pub(crate) gemma4_quant: String,
    /// Disable Gemma 4 vision tower loading (text-only mode, saves vision VRAM).
    #[arg(long)]
    pub(crate) gemma4_no_vision: bool,
    /// Optional local Inkling-2 (`inkling2_loop`) checkpoint directory (auto-detects cached
    /// `thinkingmachines/Inkling-2-Mini` snapshot when omitted).
    #[arg(long, env = "INKLING2_MODEL_DIR")]
    pub(crate) inkling2_model_dir: Option<PathBuf>,
    /// Model ID exposed in `/v1/models` and `/v1/runtime/models` for Inkling-2.
    #[arg(long, default_value = "inkling2")]
    pub(crate) inkling2_model_id: String,
    /// Full-attention KV cache bit-width for Inkling-2 (`16`/`bf16` or `4`/`rotq4`; default `16`).
    #[arg(long, default_value = "16")]
    pub(crate) inkling2_kv_bits: String,
    /// Maximum logical context window allocated for Inkling-2 KV cache (default `32768`).
    #[arg(long, default_value_t = 32_768)]
    pub(crate) inkling2_max_context: usize,
    /// Optional open-source Block-Hadamard 2-bit/ternary + EoRA MoE requantization for Inkling-2
    /// (`off`, `q2-compact`, `q2-eora32`, or `ternary-eora32`; default `off`).
    #[arg(long, default_value = "off", env = "INKLING2_REQUANT")]
    pub(crate) inkling2_requant: String,
    /// Disable native 3-layer MTP speculative decoding for Inkling-2 even if `mtp.safetensors` is
    /// present.
    #[arg(long)]
    pub(crate) inkling2_no_mtp: bool,
    /// Disable Inkling-2 multimodal vision tower loading (text-only mode, saves vision VRAM).
    #[arg(long)]
    pub(crate) inkling2_no_vision: bool,
    /// Optional local Nemotron-H (`nemotron_h`, e.g. Cascade-3-30B-A3B) checkpoint directory
    /// (auto-detects cached HF snapshots when omitted).
    #[arg(long, env = "NEMOTRON_MODEL_DIR")]
    pub(crate) nemotron_model_dir: Option<PathBuf>,
    /// Model ID exposed in `/v1/models` and `/v1/runtime/models` for Nemotron-H.
    #[arg(long, default_value = "nemotron")]
    pub(crate) nemotron_model_id: String,
    /// Attention KV cache bit-width for Nemotron-H (`16`/`bf16` or `4`/`rotq4`; default `16`).
    #[arg(long, default_value = "16")]
    pub(crate) nemotron_kv_bits: String,
    /// Maximum logical context window allocated for Nemotron-H KV cache (default `32768`).
    #[arg(long, default_value_t = 32_768)]
    pub(crate) nemotron_max_context: usize,
    /// Bounded LRU prefix snapshot slots for Nemotron-H (`0` disables prefix caching; default
    /// `4`).
    #[arg(long, default_value_t = 4)]
    pub(crate) nemotron_prefix_slots: usize,
}

#[derive(Debug, Args)]
pub(crate) struct ServeMediaArgs {
    /// Optional local Cohere Transcribe 2 ASR checkpoint directory (auto-detects HF cache).
    #[arg(long)]
    pub(crate) asr_model_dir: Option<PathBuf>,
    /// Model ID exposed in `/v1/runtime/models` for Cohere ASR.
    #[arg(long, default_value = "cohere-transcribe-nano")]
    pub(crate) asr_model_id: String,
    /// Optional trained Cohere ASR LM-Head LoRA adapter directory (`tensa train asr --out ...`).
    #[arg(long)]
    pub(crate) asr_lora: Option<PathBuf>,
    /// Optional VoxCPM2 TTS local directory or HF repo ID (auto-detects HF cache).
    #[arg(long)]
    pub(crate) tts_model: Option<String>,
    /// Model ID exposed in `/v1/runtime/models` for VoxCPM2 TTS.
    #[arg(long, default_value = "voxcpm2-8bit")]
    pub(crate) tts_model_id: String,
    /// Optional VoxCPM2 LoRA adapter checkpoint directory or `.safetensors` file.
    #[arg(long)]
    pub(crate) tts_lora: Option<PathBuf>,
    /// Optional IndexTTS-2.5 local checkpoint directory (auto-detects local HF cache).
    #[arg(long)]
    pub(crate) indextts_model_dir: Option<PathBuf>,
    /// Model ID exposed in `/v1/runtime/models` for IndexTTS-2.5.
    #[arg(long, default_value = "indextts-2.5")]
    pub(crate) indextts_model_id: String,
    /// Optional Fun-CosyVoice 3.0 local checkpoint directory (auto-detects local HF cache).
    #[arg(long, env = "COSYVOICE3_MODEL_DIR")]
    pub(crate) cosyvoice3_model_dir: Option<PathBuf>,
    /// Model ID exposed in `/v1/runtime/models` for Fun-CosyVoice 3.0.
    #[arg(long, default_value = "cosyvoice3")]
    pub(crate) cosyvoice3_model_id: String,
    /// Optional override for the TTS Talker model ID used by `WS /v1/realtime`
    /// (supports both `cosyvoice3` and `voxcpm2-*`).
    #[arg(long, env = "REALTIME_TTS_MODEL_ID")]
    pub(crate) realtime_tts_model_id: Option<String>,
    /// Optional F5-TTS v1 Base local checkpoint directory (auto-detects local Tensa/HF caches).
    #[arg(long)]
    pub(crate) f5tts_model_dir: Option<PathBuf>,
    /// Optional companion Vocos24k (`charactr/vocos-mel-24khz`) checkpoint file for F5-TTS.
    #[arg(long)]
    pub(crate) f5tts_vocos_path: Option<PathBuf>,
    /// Optional default F5-TTS LoRA `.safetensors` adapter path.
    #[arg(long)]
    pub(crate) f5tts_lora: Option<PathBuf>,
    /// Model ID exposed in `/v1/runtime/models` for F5-TTS v1 Base.
    #[arg(long, default_value = "f5-tts")]
    pub(crate) f5tts_model_id: String,
    /// Optional ACE-Music-V1-Flash local model directory (auto-detects `ACEMUSIC_MODELS_DIR`).
    #[arg(long, env = "ACEMUSIC_MODELS_DIR")]
    pub(crate) music_model_dir: Option<PathBuf>,
    /// Model ID exposed in `/v1/runtime/models` for ACE-Music.
    #[arg(long, default_value = "ace-music-v1-flash")]
    pub(crate) music_model_id: String,
    /// Optional LTX-2.5 local checkpoint directory (auto-detects `LTX_MODELS_DIR`).
    #[arg(long, env = "LTX_MODELS_DIR")]
    pub(crate) video_model_dir: Option<PathBuf>,
    /// Model ID exposed in `/v1/runtime/models` for LTX-2.5 video generation.
    #[arg(long, default_value = "ltx-2.5")]
    pub(crate) video_model_id: String,
    /// Optional Wan 2.2 FP8 / TI2V-5B local checkpoint directory (auto-detects `WAN_MODELS_DIR`
    /// and Hugging Face cache).
    #[arg(long, env = "WAN_MODELS_DIR")]
    pub(crate) wan_model_dir: Option<PathBuf>,
    /// Model ID exposed for explicit `--wan-model-dir`.
    #[arg(long, default_value = "wan-2.2-fp8")]
    pub(crate) wan_model_id: String,
    /// Optional MovieRoll local checkpoint directory (auto-detects `MOVIEROLL_MODELS_DIR` and
    /// cached `yunyangge/MovieRoll`).
    #[arg(long, env = "MOVIEROLL_MODELS_DIR")]
    pub(crate) movieroll_model_dir: Option<PathBuf>,
    /// Model ID exposed for explicit `--movieroll-model-dir`.
    #[arg(long, default_value = "movieroll-t2v-int8")]
    pub(crate) movieroll_model_id: String,
    /// Optional shared root holding MovieRoll's `vae/` and `text_encoder/` artifacts.
    #[arg(long, env = "MOVIEROLL_SHARED_ROOT")]
    pub(crate) movieroll_shared_root: Option<PathBuf>,
    /// Optional FLUX.1-schnell local checkpoint directory (auto-detects `FLUX_MODELS_DIR`).
    #[arg(long, env = "FLUX_MODELS_DIR")]
    pub(crate) image_model_dir: Option<PathBuf>,
    /// Model ID exposed in `/v1/runtime/models` for FLUX.1-schnell image generation.
    #[arg(long, default_value = "flux-schnell")]
    pub(crate) image_model_id: String,
    /// Optional Unlimited-SVG local snapshot directory (auto-detects cached
    /// `baidu/Unlimited-SVG`).
    #[arg(long, env = "UNLIMITED_SVG_MODEL_DIR")]
    pub(crate) svg_model_dir: Option<PathBuf>,
    /// Model ID exposed in `/v1/runtime/models` for Unlimited-SVG vectorization.
    #[arg(long, default_value = "unlimited-svg")]
    pub(crate) svg_model_id: String,
    /// Decoder weight precision for Unlimited-SVG (`bf16`, `q8`, `q4`).
    #[arg(long, default_value = "q8")]
    pub(crate) svg_precision: String,
    /// Optional local Fish Audio Realtime1-Mini ATD checkpoint directory (auto-detects HF cache).
    #[arg(long, env = "FISH_ATD_MODEL_DIR")]
    pub(crate) fish_atd_model_dir: Option<PathBuf>,
    /// Optional local Fish Audio Realtime1-Mini Thinker checkpoint directory (auto-detects HF
    /// cache).
    #[arg(long, env = "FISH_THINKER_MODEL_DIR")]
    pub(crate) fish_thinker_model_dir: Option<PathBuf>,
}

#[derive(Debug, Args)]
pub(crate) struct ServeExtraArgs {
    /// Optional local Strands Decider v2 checkpoint directory (auto-detects cached E2B/E4B/12B).
    #[arg(long, env = "STRANDS_DECIDER_MODEL_DIR")]
    pub(crate) decider_model_dir: Option<PathBuf>,
    /// Model ID exposed for explicit `--decider-model-dir`.
    #[arg(long, default_value = "strands-decider-e2b")]
    pub(crate) decider_model_id: String,
    /// Zero-overhead merged PEFT LoRA adapter(s) for Strands Decider (`NAME=PATH` or
    /// `NAME@BASE_ID=PATH`, repeatable or comma-separated via `TENSA_DECIDER_ADAPTERS`).
    #[arg(
        long = "decider-adapter",
        env = "TENSA_DECIDER_ADAPTERS",
        value_delimiter = ','
    )]
    pub(crate) decider_adapters: Vec<String>,
    /// Optional local EmbeddingGemma 2 checkpoint directory (auto-detects cached
    /// `google/embeddinggemma-2`).
    #[arg(long, env = "EMBED_MODEL_DIR")]
    pub(crate) embed_model_dir: Option<PathBuf>,
    /// Model ID exposed for EmbeddingGemma 2 on `POST /v1/embeddings`.
    #[arg(long, default_value = "embeddinggemma-2")]
    pub(crate) embed_model_id: String,
    /// Skip loading the EmbeddingGemma 2 vision tower (text-only mode, ~600 MiB VRAM).
    #[arg(long)]
    pub(crate) embed_no_vision: bool,
    /// Optional local `Qwen3-Reranker` checkpoint directory (auto-detects cached
    /// `Qwen/Qwen3-Reranker-0.6B`).
    #[arg(long, env = "RERANK_MODEL_DIR")]
    pub(crate) rerank_model_dir: Option<PathBuf>,
    /// Model ID exposed for `Qwen3-Reranker` on `POST /v1/rerank`.
    #[arg(long, default_value = "qwen3-reranker")]
    pub(crate) rerank_model_id: String,
    /// Optional dense Causal LM directory or preset served at `/v1/lm/*` (and
    /// `/v1/chat/completions` when Qwen4 is not configured).
    #[arg(long)]
    pub(crate) lm_model: Option<String>,
    /// Model ID exposed for `--lm-model` (defaults to the `--lm-model` value).
    #[arg(long)]
    pub(crate) lm_model_id: Option<String>,
    /// Base quantization for `--lm-model` (`q4`, `q8`, or `bf16`).
    #[arg(long, default_value = "q4")]
    pub(crate) lm_quant: String,
    /// Pre-registered PEFT LoRA adapter(s) for `--lm-model` (`NAME=PATH`, repeatable).
    #[arg(long = "lm-adapter")]
    pub(crate) lm_adapters: Vec<String>,
    /// Pre-registered Context Cartridge(s) for `--lm-model` (`NAME=PATH`, repeatable).
    #[arg(long = "lm-cartridge")]
    pub(crate) lm_cartridges: Vec<String>,
    /// Pre-registered Model Router(s) for `/v1/route` (`NAME=PATH`, repeatable).
    #[arg(long = "lm-router")]
    pub(crate) lm_routers: Vec<String>,
}

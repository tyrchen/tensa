//! Top-level `tensa` CLI parser and subcommand argument definitions.
#![forbid(unsafe_code)]

use std::path::PathBuf;

use clap::{Args, Parser, Subcommand};

use crate::{
    DEFAULT_URL, VERSION, audio_verify, batch_infer, bench, hub::DEFAULT_MODEL_PRESET,
    serve_args::ServeArgs, train,
};

#[derive(Debug, Parser)]
#[command(
    name = "tensa",
    version = VERSION,
    about = "Unified native Rust GPU AI runtime — zero-PyTorch fine-tuning & multimodal inference \
             (LLM, TTS, ASR, Music, Video, SVG)"
)]
pub(crate) struct Cli {
    /// Base URL of a running `tensa serve` daemon.
    #[arg(long, env = "TENSA_URL", default_value = DEFAULT_URL, global = true)]
    pub(crate) url: String,

    /// Enable verbose (`info`-level) diagnostic logging on CLI commands.
    #[arg(long, global = true)]
    pub(crate) verbose: bool,

    /// Automatically unload idle models on a running local `tensa serve` daemon before a direct
    /// local GPU load when available memory is insufficient (`clade:RFC-169`).
    #[arg(long, env = "TENSA_EVICT_DAEMON", global = true)]
    pub(crate) evict_daemon: bool,

    /// Unconditionally forbid direct local GPU loads whenever a local `tensa serve` daemon is
    /// already running (`clade:RFC-169`).
    #[arg(long, env = "TENSA_FORBID_LOCAL_WITH_DAEMON", global = true)]
    pub(crate) strict_no_local: bool,

    #[command(subcommand)]
    pub(crate) command: Command,
}

#[derive(Debug, Args)]
pub(crate) struct ChatArgs {
    /// Model alias or ID (`qwen4-35b-a3b`, `qwen4-instant`, `qwen4-reasoner`).
    #[arg(long, short, default_value = "qwen4-35b-a3b")]
    pub(crate) model: String,
    /// Optional local dense Causal LM directory or preset (`deepseek-r1-1.5b`, `qwen3-0.6b`)
    /// to run directly on the local GPU without `tensa serve`.
    #[arg(long)]
    pub(crate) lm_model: Option<String>,
    /// Quantization for `--lm-model` (`q4`, `q8`, or `bf16`).
    #[arg(long, default_value = "q4")]
    pub(crate) quant: String,
    /// Optional PEFT LoRA adapter directory to hot-attach to `--lm-model`.
    #[arg(long)]
    pub(crate) adapter: Option<PathBuf>,
    /// Optional Context Cartridge soft-prefix directory to attach to `--lm-model`.
    #[arg(long)]
    pub(crate) cartridge: Option<PathBuf>,
    /// Optional system prompt.
    #[arg(long)]
    pub(crate) system: Option<String>,
    /// Sampling temperature.
    #[arg(long)]
    pub(crate) temperature: Option<f32>,
    /// Maximum output tokens per reply.
    #[arg(long, default_value_t = 4096)]
    pub(crate) max_tokens: usize,
    /// Reasoning effort (`off`, `low`, `high`, `xhigh`).
    #[arg(long)]
    pub(crate) reasoning_effort: Option<String>,
    /// Optional Bearer API key.
    #[arg(long, env = "TENSA_API_KEY", hide_env_values = true)]
    pub(crate) api_key: Option<String>,
    /// Optional one-shot prompt (enters interactive REPL when omitted).
    pub(crate) prompt: Option<String>,
}

#[derive(Debug, Args)]
pub(crate) struct TtsArgs {
    /// Text to synthesize (omit when using `--list-voices`).
    pub(crate) text: Option<String>,
    /// List available built-in presets and saved cloned voices.
    #[arg(long)]
    pub(crate) list_voices: bool,
    /// Model ID override (defaults to the registered TTS model).
    #[arg(long, short)]
    pub(crate) model: Option<String>,
    /// Built-in preset ID or saved voice library name.
    #[arg(long, short = 'v')]
    pub(crate) voice: Option<String>,
    /// Natural-language style / voice-design instruction.
    #[arg(long)]
    pub(crate) instruct: Option<String>,
    /// Reference WAV file for zero-shot timbre cloning.
    #[arg(long)]
    pub(crate) ref_audio: Option<PathBuf>,
    /// Prompt WAV file for continuation ("Ultimate Cloning", pair with `--prompt-text`).
    #[arg(long)]
    pub(crate) prompt_audio: Option<PathBuf>,
    /// Verbatim transcript corresponding to `--prompt-audio`.
    #[arg(long)]
    pub(crate) prompt_text: Option<String>,
    /// Playback speed multiplier (`0.5..=2.0`).
    #[arg(long, default_value_t = 1.0)]
    pub(crate) speed: f32,
    /// Pitch fine-tuning in semitones (`-6.0..=+6.0`).
    #[arg(long, default_value_t = 0.0)]
    pub(crate) pitch: f32,
    /// 8-class emotion vector for IndexTTS-2.5 (`happy:0.6,calm:0.2` or 8 floats).
    #[arg(long)]
    pub(crate) emo: Option<String>,
    /// Emotion blending alpha for IndexTTS-2.5 (`0.0..=2.0`, default `1.0`).
    #[arg(long)]
    pub(crate) emo_alpha: Option<f32>,
    /// GPT sampling temperature for IndexTTS-2.5 (`0.05..=2.0`).
    #[arg(long)]
    pub(crate) temperature: Option<f32>,
    /// GPT top-k for IndexTTS-2.5 (`0..=8194`, default `3`).
    #[arg(long)]
    pub(crate) top_k: Option<u32>,
    /// Language hint (`zh` or `en`).
    #[arg(long, short)]
    pub(crate) language: Option<String>,
    /// Output audio format (`wav` or `pcm`).
    #[arg(long, default_value = "wav")]
    pub(crate) format: String,
    /// Optional per-request `X-Tensa-Keep-Alive` override (e.g. `0`, `60s`, `-1`).
    #[arg(long)]
    pub(crate) keep_alive: Option<String>,
    /// Output file path.
    #[arg(long, short, default_value = "out.wav")]
    pub(crate) output: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct AsrArgs {
    /// Audio file path (WAV, MP3, FLAC, M4A/AAC, OGG, etc.).
    pub(crate) audio: PathBuf,
    /// Model ID override (defaults to the registered ASR model).
    #[arg(long, short)]
    pub(crate) model: Option<String>,
    /// Spoken language code (`auto`, `en`, `zh`, `ja`, `ko`, `de`, `fr`, `es`, ...).
    #[arg(long, short)]
    pub(crate) language: Option<String>,
    /// Response format (`text`, `json`, `verbose_json`, `srt`, `vtt`).
    #[arg(long, short, default_value = "text")]
    pub(crate) format: String,
    /// Use verbatim transcription mode (keeps fillers and hesitations).
    #[arg(long)]
    pub(crate) verbatim: bool,
    /// Include 10 ms word-level timestamps.
    #[arg(long)]
    pub(crate) timestamps: bool,
    /// Run single-encode dual-track (`verbatim` + `clean` + filler diff) transcription.
    #[arg(long)]
    pub(crate) dual: bool,
    /// Run decoder-free forced alignment against this reference transcript.
    #[arg(long)]
    pub(crate) align_text: Option<String>,
    /// Optional per-request `X-Tensa-Keep-Alive` override (e.g. `0`, `60s`, `-1`).
    #[arg(long)]
    pub(crate) keep_alive: Option<String>,
    /// Optional file path to save the output (prints to stdout when omitted).
    #[arg(long, short)]
    pub(crate) output: Option<PathBuf>,
}

#[derive(Debug, Args)]
pub(crate) struct MusicArgs {
    /// Musical prompt / caption (omit when using `--preset` or `--list-presets`).
    pub(crate) prompt: Option<String>,
    /// Built-in style preset ID (e.g. `motif-tech`, `lofi-rain`).
    #[arg(long)]
    pub(crate) preset: Option<String>,
    /// List curated built-in music presets and exit.
    #[arg(long)]
    pub(crate) list_presets: bool,
    /// Optional lyrics (omit for instrumental music).
    #[arg(long)]
    pub(crate) lyrics: Option<String>,
    /// Target duration in seconds (`1..=600`).
    #[arg(long, short)]
    pub(crate) duration: Option<u16>,
    /// Target tempo in BPM (`20..=300`).
    #[arg(long)]
    pub(crate) bpm: Option<u16>,
    /// Optional deterministic RNG seed.
    #[arg(long)]
    pub(crate) seed: Option<u64>,
    /// Model ID override (defaults to the registered music model).
    #[arg(long, short)]
    pub(crate) model: Option<String>,
    /// Optional per-request `X-Tensa-Keep-Alive` override (e.g. `0`, `60s`, `-1`).
    #[arg(long)]
    pub(crate) keep_alive: Option<String>,
    /// Output 24-bit stereo 48 kHz WAV file path.
    #[arg(long, short, default_value = "song.wav")]
    pub(crate) output: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct VideoArgs {
    /// Video scene description prompt.
    pub(crate) prompt: String,
    /// Quality preset for LTX-2.5 (`draft`, `balanced`, `cinema`).
    #[arg(long, default_value = "balanced")]
    pub(crate) quality: String,
    /// Output pixel width (Wan 2.2: multiple of 16 for A14B or 32 for 5B).
    #[arg(long)]
    pub(crate) width: Option<usize>,
    /// Output pixel height (Wan 2.2: multiple of 16 for A14B or 32 for 5B).
    #[arg(long)]
    pub(crate) height: Option<usize>,
    /// Number of pixel video frames (`8*k+1` for LTX-2.5; `4*k+1` for Wan 2.2; `16*k+1` for
    /// MovieRoll).
    #[arg(long, default_value_t = 49)]
    pub(crate) frames: usize,
    /// Output frame rate in Hz (defaults to model native: 24 for LTX/Wan 5B, 16 for MovieRoll/Wan
    /// A14B).
    #[arg(long)]
    pub(crate) fps: Option<f32>,
    /// Optional repeatable multi-event prompts for MovieRoll long-form scene transitions.
    #[arg(long = "event")]
    pub(crate) events: Vec<String>,
    /// Enable live incremental fragmented MP4 streaming during MovieRoll rollout.
    #[arg(long)]
    pub(crate) stream_playback: bool,
    /// Optional override for MovieRoll clean-history context noise sigma (`[0.0, 1.0)`).
    #[arg(long)]
    pub(crate) context_noise: Option<f32>,
    /// Denoising steps for Wan 2.2 (`4..=100`, default `8` for FP8 LoRA / `20` for 5B).
    #[arg(long)]
    pub(crate) steps: Option<usize>,
    /// Classifier-free guidance scale for Wan 2.2 (`1.0` for distilled LoRA, `5.0` standard).
    #[arg(long)]
    pub(crate) guidance_scale: Option<f32>,
    /// Negative prompt for Wan 2.2 classifier-free guidance.
    #[arg(long)]
    pub(crate) negative_prompt: Option<String>,
    /// FlowMatch timestep shift for Wan 2.2 (default `5.0`).
    #[arg(long)]
    pub(crate) shift: Option<f32>,
    /// Random seed.
    #[arg(long, default_value_t = 10)]
    pub(crate) seed: u64,
    /// Disable synchronized 48 kHz stereo audio generation (LTX-2.5).
    #[arg(long)]
    pub(crate) no_audio: bool,
    /// Optional first-frame keyframe image path (PNG/JPEG/WebP) for Image-to-Video (I2V).
    #[arg(long)]
    pub(crate) image: Option<PathBuf>,
    /// Optional last-frame keyframe image path for first-to-last frame interpolation.
    #[arg(long)]
    pub(crate) last_image: Option<PathBuf>,
    /// Anchor both first and last frames to `--image` to produce a seamless loop.
    #[arg(long)]
    pub(crate) loop_image: bool,
    /// Keyframe conditioning strength in `(0.0, 1.0]` (default `0.95`).
    #[arg(long)]
    pub(crate) conditioning_strength: Option<f32>,
    /// Model ID override (`movieroll-t2v-int8`, `movieroll-i2v-int8`, `wan-2.2-fp8`,
    /// `wan-2.2-5b`, `ltx-2.5`).
    #[arg(long, short)]
    pub(crate) model: Option<String>,
    /// Optional per-request `X-Tensa-Keep-Alive` override (e.g. `0`, `60s`, `-1`).
    #[arg(long)]
    pub(crate) keep_alive: Option<String>,
    /// Output MP4 file path.
    #[arg(long, short, default_value = "out.mp4")]
    pub(crate) output: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct SvgArgs {
    /// Input raster image path (PNG, JPEG, WebP, etc.).
    pub(crate) image: PathBuf,
    /// Maximum SVG tokens to generate (default: `8192`).
    #[arg(long)]
    pub(crate) max_tokens: Option<usize>,
    /// Sampling temperature (`0.0` for greedy deterministic output).
    #[arg(long)]
    pub(crate) temperature: Option<f32>,
    /// Nucleus sampling top-p (`0.0..=1.0`).
    #[arg(long)]
    pub(crate) top_p: Option<f32>,
    /// Optional deterministic RNG seed.
    #[arg(long)]
    pub(crate) seed: Option<u64>,
    /// Model ID override (defaults to the registered SVG model).
    #[arg(long, short)]
    pub(crate) model: Option<String>,
    /// Optional per-request `X-Tensa-Keep-Alive` override (e.g. `0`, `60s`, `-1`).
    #[arg(long)]
    pub(crate) keep_alive: Option<String>,
    /// Output `.svg` file path.
    #[arg(long, short, default_value = "out.svg")]
    pub(crate) output: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct ImageArgs {
    /// Image description prompt.
    pub(crate) prompt: String,
    /// Output image dimensions (`WxH`, multiples of 16, e.g. `1024x1024`, `1024x768`).
    #[arg(long, default_value = "1024x1024")]
    pub(crate) size: String,
    /// Number of denoising steps (`1..=50`, default `4` for FLUX.1-schnell).
    #[arg(long, default_value_t = 4)]
    pub(crate) steps: usize,
    /// Deterministic RNG seed.
    #[arg(long, default_value_t = 42)]
    pub(crate) seed: u64,
    /// Runtime `.safetensors` LoRA adapter (`PATH` or `PATH:SCALE`, repeatable up to 8).
    #[arg(long = "lora")]
    pub(crate) loras: Vec<String>,
    /// Model ID override (defaults to the registered image model).
    #[arg(long, short)]
    pub(crate) model: Option<String>,
    /// Optional per-request `X-Tensa-Keep-Alive` override (e.g. `0`, `60s`, `-1`).
    #[arg(long)]
    pub(crate) keep_alive: Option<String>,
    /// Output PNG file path.
    #[arg(long, short, default_value = "image.png")]
    pub(crate) output: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct DecideArgs {
    /// Text state evaluated by all questions.
    #[arg(long, short)]
    pub(crate) state: Option<String>,
    /// Image file path(s) attached to the state (PNG/JPEG/WEBP/GIF, repeatable).
    #[arg(long = "image", short = 'i')]
    pub(crate) images: Vec<PathBuf>,
    /// Binary yes/no (`noul`) question (repeatable).
    #[arg(long = "noul")]
    pub(crate) nouls: Vec<String>,
    /// Categorical choice (`QUESTION=opt1,opt2` or `QUESTION=opt1:desc,opt2:desc`,
    /// repeatable).
    #[arg(long = "choice")]
    pub(crate) choices: Vec<String>,
    /// Ordered score (`QUESTION=level0,level1,level2`, repeatable).
    #[arg(long = "score")]
    pub(crate) scores: Vec<String>,
    /// Optional path to a raw System-One JSON request file.
    #[arg(long = "json")]
    pub(crate) json_file: Option<PathBuf>,
    /// Model ID override (e.g. `strands-decider-e2b`, `strands-decider-e4b`,
    /// `strands-decider-12b`).
    #[arg(long, short)]
    pub(crate) model: Option<String>,
    /// Optional per-request `X-Tensa-Keep-Alive` override (e.g. `0`, `60s`, `-1`).
    #[arg(long)]
    pub(crate) keep_alive: Option<String>,
    /// Print raw JSON response instead of formatted probabilities.
    #[arg(long)]
    pub(crate) raw: bool,
}

#[derive(Debug, Args)]
pub(crate) struct EmbedArgs {
    /// Text input(s) to embed (pass multiple for batch embedding or `--cosine` comparison).
    pub(crate) inputs: Vec<String>,
    /// Image file path(s) to embed alongside optional text (PNG/JPEG/WEBP/GIF, repeatable).
    #[arg(long = "image", short = 'i')]
    pub(crate) images: Vec<PathBuf>,
    /// Model ID override (defaults to `embeddinggemma-2`).
    #[arg(long, short)]
    pub(crate) model: Option<String>,
    /// Optional Matryoshka (MRL) output dimension truncation (`1..=768`, e.g. `128`, `256`,
    /// `512`, `768`).
    #[arg(long, short = 'd')]
    pub(crate) dimensions: Option<usize>,
    /// Optional SentenceTransformers task prompt (`query`, `document`, `STS`,
    /// `Classification`, `Clustering`, `CodeRetrieval`, etc.).
    #[arg(long, short = 't')]
    pub(crate) task: Option<String>,
    /// Optional document title (`title: <TITLE> | text: <TEXT>`).
    #[arg(long)]
    pub(crate) title: Option<String>,
    /// Output vector encoding (`float` or `base64`).
    #[arg(long, default_value = "float")]
    pub(crate) encoding_format: String,
    /// Disable L2 normalization on output vectors.
    #[arg(long)]
    pub(crate) no_normalize: bool,
    /// Print pairwise cosine similarity matrix when embedding 2+ items.
    #[arg(long)]
    pub(crate) cosine: bool,
    /// Optional per-request `X-Tensa-Keep-Alive` override (e.g. `0`, `60s`, `-1`).
    #[arg(long)]
    pub(crate) keep_alive: Option<String>,
    /// Print raw OpenAI JSON response.
    #[arg(long)]
    pub(crate) raw: bool,
}

#[derive(Debug, Args)]
pub(crate) struct RerankArgs {
    /// Model ID override (defaults to the registered reranker model on the daemon).
    #[arg(long, short)]
    pub(crate) model: Option<String>,
    /// Query text to score candidate documents against.
    #[arg(long, short)]
    pub(crate) query: String,
    /// Candidate document text to score and rank (repeatable: `--doc A --doc B`).
    #[arg(long = "doc", short = 'd', required = true)]
    pub(crate) docs: Vec<String>,
    /// Return only the top N highest-scoring documents.
    #[arg(long)]
    pub(crate) top_n: Option<usize>,
    /// Echo matched document text inside each ranked result.
    #[arg(long)]
    pub(crate) return_documents: bool,
    /// Optional custom task instruction overriding the default `Qwen3-Reranker` instruction.
    #[arg(long)]
    pub(crate) instruction: Option<String>,
    /// Optional per-request `X-Tensa-Keep-Alive` override (e.g. `0`, `60s`, `-1`).
    #[arg(long)]
    pub(crate) keep_alive: Option<String>,
    /// Print raw JSON response.
    #[arg(long)]
    pub(crate) raw: bool,
}

#[derive(Debug, Subcommand)]
pub(crate) enum Command {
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
    /// Native zero-Python GPU throughput & latency benchmark suite (`serve` HTTP/SSE & `batch`
    /// offline `ContinuousBatchEngine`).
    Bench(bench::BenchArgs),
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

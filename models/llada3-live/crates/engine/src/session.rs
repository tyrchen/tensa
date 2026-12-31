//! Full-duplex 400 ms `Thinker || Talker || Code2Wav` session orchestrator with instant `<listen>`
//! barge-in cancellation, asynchronous `<delegation>` injection, and per-stage latency telemetry
//! (`clade:RFC-175`, `clade:DES-598`, `clade:PLAN-147`).
#![forbid(unsafe_code)]

use std::{
    fmt,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use rand::rngs::StdRng;
use serde::{Deserialize, Serialize};
use tensa_core::Backend;
use tokenizers::Tokenizer;

use crate::{
    audio_enc::{AuTLeft8State, AudioEncoder, AudioEncoderWeights},
    code2wav::{Code2WavDecoder, Code2WavStreamState, Code2WavWeights},
    config::{
        DUPLEX_CHUNK_SAMPLES, DecodeMode, Llada3LiveRootConfig, Llada3TalkerRootConfig,
        Llada3ThinkerRootConfig, THINKER_AUDIO_END_TOKEN_ID, THINKER_AUDIO_START_TOKEN_ID,
        THINKER_IM_START_TOKEN_ID, THINKER_NEWLINE_TOKEN_ID, WeightPrecision, read_bounded_json,
        safe_join_relative,
    },
    error::{Llada3Error, Result},
    ops::{Llada3Backend, Llada3Ops},
    protocol::{DelegationParser, DuplexProtocol, DuplexState, MAX_DUPLEX_CHUNK_TOKENS},
    router::ThinkerToTalkerRouter,
    talker::{TalkerCache, TalkerEngine, TalkerFrameResult, TalkerSamplingConfig, make_talker_rng},
    talker_weights::TalkerWeights,
    thinker::{ThinkerCache, ThinkerEngine},
    weights::ThinkerWeights,
};

/// Batch size for chunked Thinker prompt / delegation prefill.
const THINKER_PREFILL_CHUNK: usize = 64;

/// Configuration for a [`FullDuplexSession`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct FullDuplexConfig {
    /// Thinker decoding mode (`Ar` default for bandwidth-bound Apple Silicon; `SelfSpec` for
    /// high-HBM CUDA).
    pub decode_mode: DecodeMode,
    /// Talker sampling configuration.
    pub sampling: TalkerSamplingConfig,
    /// Allocated Thinker context capacity in tokens.
    pub max_thinker_seq: usize,
    /// Allocated Talker KV capacity in frames.
    pub max_talker_seq: usize,
    /// Maximum 80 ms acoustic frames synthesized per 400 ms duplex chunk (`5` = 400 ms).
    pub frames_per_chunk: usize,
    /// Enable Scheme-2 FP32 RoPE Delta KV Reindex between Talker chunks.
    pub enable_kv_reindex: bool,
    /// Fixed speaker name from `talker/config.json`.
    pub speaker: String,
    /// Optional Talker target language (e.g. `Some("chinese")`, `Some("english")`, or `None` for
    /// language-agnostic nothink mode).
    pub language: Option<String>,
    /// Optional system prompt override (defaults to `thinker/config.json` `duplex.system_prompt`
    /// with Beijing date line when a tokenizer is present).
    pub system_prompt: Option<String>,
    /// Automatically derive ChatML system/user/assistant framing from `thinker/tokenizer.json`
    /// when loaded and `chunk_prefix_ids`/`chunk_suffix_ids` are empty (`true`).
    pub auto_chatml_framing: bool,
    /// Optional ChatML chunk prefix token IDs prepended before the 5 AuT embeddings on every
    /// 400 ms duplex tick (e.g., `<|im_start|>user\n<|audio_start|>`).
    pub chunk_prefix_ids: Vec<u32>,
    /// Optional ChatML chunk suffix token IDs appended after the 5 AuT embeddings on every 400 ms
    /// duplex tick (e.g., `<|audio_end|><|im_end|>\n<|im_start|>assistant\n`).
    pub chunk_suffix_ids: Vec<u32>,
    /// Optional Talker role prefix text token IDs (e.g., `<|im_start|>assistant\n`).
    pub talker_role_ids: Vec<u32>,
    /// Optional Talker language/control codec IDs placed in the composite header.
    pub talker_ctrl_codec_ids: Vec<u32>,
}

impl Default for FullDuplexConfig {
    fn default() -> Self {
        Self {
            decode_mode: DecodeMode::Ar,
            sampling: TalkerSamplingConfig::default(),
            max_thinker_seq: 4096,
            max_talker_seq: 1024,
            frames_per_chunk: 5,
            enable_kv_reindex: true,
            speaker: "llada_female".to_owned(),
            language: None,
            system_prompt: None,
            auto_chatml_framing: true,
            chunk_prefix_ids: Vec::new(),
            chunk_suffix_ids: Vec::new(),
            talker_role_ids: Vec::new(),
            talker_ctrl_codec_ids: Vec::new(),
        }
    }
}

/// Per-400 ms chunk execution latency breakdown.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub struct DuplexChunkTelemetry {
    /// Zero-based 400 ms chunk index in this session.
    pub chunk_index: u64,
    /// AuT Left-8 streaming audio encoder latency in milliseconds.
    pub aut_ms: f64,
    /// Thinker audio prefill + up to 5-token chunk decode latency in milliseconds.
    pub thinker_ms: f64,
    /// Talker 28L Backbone + 19L Temporal MTP synthesis latency in milliseconds.
    pub talker_ms: f64,
    /// Code2Wav 12 Hz -> 24 kHz vocoder latency in milliseconds.
    pub code2wav_ms: f64,
    /// Total wall-clock cycle latency in milliseconds (target `< 400.0 ms`, ideal `< 120.0 ms`).
    pub cycle_ms: f64,
    /// Number of 80 ms audio frames emitted in this chunk (`0..=frames_per_chunk`).
    pub frames_emitted: usize,
    /// Real-time factor (`cycle_ms / 400.0`; `< 1.0` means faster than real time).
    pub rtf: f64,
}

/// Streaming events emitted during one 400 ms full-duplex cycle.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum DuplexTurnEvent {
    /// Duplex protocol state transitioned (e.g., `Silence -> Response`, `Response -> Listen`).
    StateChanged {
        /// Prior state.
        from: DuplexState,
        /// New state.
        to: DuplexState,
    },
    /// Thinker produced spoken text tokens for this 400 ms tick.
    TextDelta {
        /// Raw Thinker token IDs emitted.
        thinker_token_ids: Vec<u32>,
        /// Mapped Talker text token IDs produced by `ThinkerToTalkerRouter`.
        talker_token_ids: Vec<u32>,
        /// Decoded spoken UTF-8 text fragment (empty when no tokenizer/decoder is attached).
        spoken_text: String,
    },
    /// One 80 ms 24 kHz PCM audio frame emitted by Talker + Code2Wav (`1920` samples in canonical
    /// config).
    AudioFrame {
        /// Monotonic utterance epoch (drop any frame whose epoch != active epoch).
        utterance_epoch: u64,
        /// Zero-based frame index within the active utterance.
        frame_index: usize,
        /// 24 kHz mono FP32 PCM samples clamped to `[-1.0, 1.0]`.
        pcm_24k: Vec<f32>,
    },
    /// Thinker emitted an asynchronous `<delegation>...</delegation>` block for external execution.
    DelegationCall {
        /// Raw inner payload between `<delegation>` and `</delegation>`.
        payload: String,
    },
    /// Immediate barge-in cancellation triggered (`<listen>` token or explicit caller interrupt).
    BargeInCancelled {
        /// Epoch that was cancelled.
        cancelled_epoch: u64,
        /// Newly active epoch.
        new_epoch: u64,
    },
    /// Per-chunk stage timing telemetry.
    Telemetry(DuplexChunkTelemetry),
}

/// Immutable, shareable GPU-resident `LLaDA3.0-Live` multi-component weight bundle.
///
/// Multiple isolated [`FullDuplexSession`]s can be spawned from a single [`Llada3LiveBundle`] via
/// [`Self::create_session`] with zero weight duplication and isolated per-session KV/KDA/vocoder
/// caches.
pub struct Llada3LiveBundle<B: Backend> {
    dev: Arc<B>,
    ops: Arc<Llada3Ops<B>>,
    thinker_root_cfg: Llada3ThinkerRootConfig,
    talker_root_cfg: Llada3TalkerRootConfig,
    audio_weights: Arc<AudioEncoderWeights<B>>,
    thinker_weights: Arc<ThinkerWeights<B>>,
    talker_weights: Arc<TalkerWeights<B>>,
    code2wav_weights: Arc<Code2WavWeights<B>>,
    router: ThinkerToTalkerRouter,
    thinker_tokenizer: Option<Arc<Tokenizer>>,
}

impl<B: Backend> fmt::Debug for Llada3LiveBundle<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Llada3LiveBundle")
            .field("memory_bytes", &self.memory_bytes())
            .field("router_mappings", &self.router.mapping_len())
            .finish_non_exhaustive()
    }
}

impl<B: Llada3Backend> Llada3LiveBundle<B> {
    /// Loads a full `inclusionAI/LLaDA3.0-Live` checkpoint directory (`config.json`, `thinker/`,
    /// `talker/`, `router/`) under `precision`.
    ///
    /// # Errors
    ///
    /// Propagates path validation, I/O, safetensors, or GPU allocation errors.
    pub fn load_from_dir(dev: Arc<B>, root_dir: &Path, precision: WeightPrecision) -> Result<Self> {
        let root_cfg: Llada3LiveRootConfig = if root_dir.join("config.json").exists() {
            read_bounded_json(&root_dir.join("config.json"), "config.json")?
        } else {
            Llada3LiveRootConfig {
                model_name: "LLaDA3.0-Live".to_owned(),
                component_paths: Default::default(),
            }
        };
        let thinker_dir = safe_join_relative(root_dir, &root_cfg.component_paths.thinker)?;
        let talker_dir = safe_join_relative(root_dir, &root_cfg.component_paths.talker)?;
        let router_dir = safe_join_relative(root_dir, &root_cfg.component_paths.router)?;

        let ops = Arc::new(dev.load_llada3_ops()?);
        let thinker_root_cfg = Llada3ThinkerRootConfig::load_from_dir(&thinker_dir)?;
        let talker_root_cfg = Llada3TalkerRootConfig::load_from_dir(&talker_dir)?;

        let audio_weights = Arc::new(AudioEncoderWeights::load_from_dir(
            dev.as_ref(),
            &thinker_dir,
            thinker_root_cfg.thinker_config.audio_config.clone(),
            precision,
        )?);
        let thinker_weights = Arc::new(ThinkerWeights::load_from_dir(
            dev.as_ref(),
            &thinker_dir,
            thinker_root_cfg.thinker_config.text_config.clone(),
            precision,
        )?);
        let talker_weights = Arc::new(TalkerWeights::load_from_dir(
            dev.as_ref(),
            &talker_dir,
            precision,
        )?);
        let code2wav_weights = Arc::new(Code2WavWeights::load_from_dir(dev.as_ref(), &talker_dir)?);
        let router = ThinkerToTalkerRouter::load_from_dir(&router_dir)?;
        let tokenizer_path = thinker_dir.join("tokenizer.json");
        let thinker_tokenizer = if tokenizer_path.is_file() {
            let tok = Tokenizer::from_file(&tokenizer_path).map_err(|e| {
                Llada3Error::invalid_arg(
                    "thinker/tokenizer.json",
                    format!("failed to load tokenizer: {e}"),
                )
            })?;
            Some(Arc::new(tok))
        } else {
            None
        };

        Ok(Self {
            dev,
            ops,
            thinker_root_cfg,
            talker_root_cfg,
            audio_weights,
            thinker_weights,
            talker_weights,
            code2wav_weights,
            router,
            thinker_tokenizer,
        })
    }

    /// Builds a deterministic synthetic `LLaDA3.0-Live` bundle from explicit configs for E2E
    /// testing or full-scale hardware benchmarking.
    ///
    /// # Errors
    ///
    /// Propagates validation or GPU allocation errors.
    pub fn synthetic(
        dev: Arc<B>,
        thinker_root_cfg: Llada3ThinkerRootConfig,
        talker_root_cfg: Llada3TalkerRootConfig,
        precision: WeightPrecision,
        seed: u64,
    ) -> Result<Self> {
        thinker_root_cfg.validate()?;
        talker_root_cfg.validate()?;
        let ops = Arc::new(dev.load_llada3_ops()?);
        let audio_weights = Arc::new(AudioEncoderWeights::synthetic(
            dev.as_ref(),
            thinker_root_cfg.thinker_config.audio_config.clone(),
            precision,
            seed,
        )?);
        let thinker_weights = Arc::new(ThinkerWeights::synthetic(
            dev.as_ref(),
            thinker_root_cfg.thinker_config.text_config.clone(),
            precision,
            seed.wrapping_add(1),
        )?);
        let talker_weights = Arc::new(TalkerWeights::synthetic(
            dev.as_ref(),
            talker_root_cfg.clone(),
            precision,
            seed.wrapping_add(2),
        )?);
        let code2wav_weights = Arc::new(Code2WavWeights::synthetic(
            dev.as_ref(),
            talker_root_cfg.decoder_config.clone(),
            seed.wrapping_add(3),
        )?);
        let router = ThinkerToTalkerRouter::synthetic(
            thinker_root_cfg.vocab_size,
            talker_root_cfg.talker_config.text_vocab_size,
        );
        Ok(Self {
            dev,
            ops,
            thinker_root_cfg,
            talker_root_cfg,
            audio_weights,
            thinker_weights,
            talker_weights,
            code2wav_weights,
            router,
            thinker_tokenizer: None,
        })
    }
}

impl<B: Backend> Llada3LiveBundle<B> {
    /// Returns the optional Thinker Hugging Face tokenizer loaded from `thinker/tokenizer.json`.
    #[must_use]
    pub fn thinker_tokenizer(&self) -> Option<&Arc<Tokenizer>> {
        self.thinker_tokenizer.as_ref()
    }

    /// Decodes Thinker token IDs into UTF-8 text when `thinker/tokenizer.json` is loaded.
    #[must_use]
    pub fn decode_thinker_tokens(&self, ids: &[u32]) -> String {
        decode_with_tokenizer(self.thinker_tokenizer.as_deref(), ids)
    }

    /// Encodes plain UTF-8 text into Thinker token IDs without extra special tokens.
    ///
    /// # Errors
    ///
    /// Returns [`Llada3Error::InvalidArg`] if no tokenizer is loaded or encoding fails.
    pub fn encode_thinker_text(&self, text: &str) -> Result<Vec<u32>> {
        let Some(tok) = self.thinker_tokenizer.as_deref() else {
            return Err(Llada3Error::invalid_arg(
                "thinker_tokenizer",
                "thinker/tokenizer.json is not loaded in this bundle",
            ));
        };
        let enc = tok.encode(text, false).map_err(|e| {
            Llada3Error::invalid_arg("thinker_tokenizer", format!("encode failed: {e}"))
        })?;
        Ok(enc.get_ids().to_vec())
    }

    /// Spawns a fresh, isolated [`FullDuplexSession`] sharing this bundle's immutable GPU weights
    /// with independent per-session KV, KDA, Talker, and Code2Wav streaming caches.
    ///
    /// # Errors
    ///
    /// Propagates engine or cache allocation errors.
    pub fn create_session(&self, cfg: FullDuplexConfig) -> Result<FullDuplexSession<B>> {
        let left_ctx = self.thinker_root_cfg.duplex.audio_left_context_chunks;
        let audio_enc = AudioEncoder::new(
            Arc::clone(&self.dev),
            Arc::clone(&self.ops),
            Arc::clone(&self.audio_weights),
            left_ctx,
        )?;
        let audio_state = AuTLeft8State::new(left_ctx);

        let thinker = ThinkerEngine::new(
            Arc::clone(&self.dev),
            Arc::clone(&self.ops),
            Arc::clone(&self.thinker_weights),
            THINKER_PREFILL_CHUNK,
        )?;
        let thinker_cache = thinker.new_cache(cfg.max_thinker_seq)?;

        let talker = TalkerEngine::new(
            Arc::clone(&self.dev),
            Arc::clone(&self.ops),
            Arc::clone(&self.talker_weights),
            128,
        )?;
        let talker_cache = talker.create_cache(cfg.max_talker_seq)?;

        let code2wav = Code2WavDecoder::new(
            Arc::clone(&self.dev),
            Arc::clone(&self.ops),
            Arc::clone(&self.code2wav_weights),
            cfg.frames_per_chunk.max(1),
        )?;
        let code2wav_state = code2wav.create_state()?;

        let protocol = DuplexProtocol::new(
            &self.thinker_root_cfg.duplex.protocol,
            self.thinker_root_cfg.audio_token_id,
        );
        let rng = make_talker_rng(cfg.sampling.seed);

        // Derive upstream ChatML duplex chunk framing & system prompt prefill automatically when
        // `thinker/tokenizer.json` is loaded and the caller did not pass custom framing IDs.
        let (
            first_prefix_ids,
            next_prefix_ids,
            suffix_pre_feedback_ids,
            suffix_post_feedback_ids,
            auto_sys_ids,
        ) = if cfg.auto_chatml_framing
            && cfg.chunk_prefix_ids.is_empty()
            && cfg.chunk_suffix_ids.is_empty()
            && let Some(tok) = self.thinker_tokenizer.as_deref()
        {
            let user_hdr = encode_plain(tok, "user\n")?;
            let asst_hdr = encode_plain(tok, "assistant\n")?;
            let sys_hdr = encode_plain(tok, "system\n")?;
            let im_end = self.thinker_root_cfg.duplex.protocol.ids.im_end;

            let mut first_pre = Vec::with_capacity(user_hdr.len() + 2);
            first_pre.push(THINKER_IM_START_TOKEN_ID);
            first_pre.extend_from_slice(&user_hdr);
            first_pre.push(THINKER_AUDIO_START_TOKEN_ID);

            let mut next_pre = Vec::with_capacity(first_pre.len() + 1);
            next_pre.push(THINKER_NEWLINE_TOKEN_ID);
            next_pre.extend_from_slice(&first_pre);

            let suf_pre = vec![THINKER_AUDIO_END_TOKEN_ID];
            let mut suf_post = Vec::with_capacity(asst_hdr.len() + 3);
            suf_post.push(im_end);
            suf_post.push(THINKER_NEWLINE_TOKEN_ID);
            suf_post.push(THINKER_IM_START_TOKEN_ID);
            suf_post.extend_from_slice(&asst_hdr);

            let raw_prompt = cfg
                .system_prompt
                .as_deref()
                .unwrap_or(self.thinker_root_cfg.duplex.system_prompt.as_str());
            let sys_ids = if raw_prompt.trim().is_empty() {
                Vec::new()
            } else {
                let stamped = stamp_beijing_date(raw_prompt);
                let body = encode_plain(tok, &stamped)?;
                let mut ids = Vec::with_capacity(sys_hdr.len() + body.len() + 3);
                ids.push(THINKER_IM_START_TOKEN_ID);
                ids.extend_from_slice(&sys_hdr);
                ids.extend_from_slice(&body);
                ids.push(im_end);
                ids.push(THINKER_NEWLINE_TOKEN_ID);
                ids
            };

            (first_pre, next_pre, suf_pre, suf_post, sys_ids)
        } else {
            (
                cfg.chunk_prefix_ids.clone(),
                cfg.chunk_prefix_ids.clone(),
                Vec::new(),
                cfg.chunk_suffix_ids.clone(),
                Vec::new(),
            )
        };

        let mut session = FullDuplexSession {
            dev: Arc::clone(&self.dev),
            cfg,
            thinker_root_cfg: self.thinker_root_cfg.clone(),
            talker_root_cfg: self.talker_root_cfg.clone(),
            thinker_tokenizer: self.thinker_tokenizer.clone(),
            audio_enc,
            audio_state,
            thinker,
            thinker_cache,
            protocol,
            current_state: DuplexState::Silence,
            delegation: DelegationParser::default(),
            router: self.router.clone(),
            talker,
            talker_cache,
            code2wav,
            code2wav_state,
            rng,
            utterance_epoch: Arc::new(AtomicU64::new(1)),
            barge_in_cancel: Arc::new(AtomicBool::new(false)),
            chunk_index: 0,
            utterance_frame_index: 0,
            utterance_chunk_count: 0,
            chunk_frame_index: 0,
            text_eos_sent: false,
            utterance_active: false,
            utterance_turn_eos: false,
            deferred_commit_token: None,
            pending_talker_tokens: Vec::new(),
            pending_delegation_feedback: Vec::new(),
            talker_chunk_start_kv: 0,
            talker_prefilled: false,
            first_prefix_ids,
            next_prefix_ids,
            suffix_pre_feedback_ids,
            suffix_post_feedback_ids,
        };
        if !auto_sys_ids.is_empty() {
            session.prefill_system_prompt(&auto_sys_ids)?;
        }
        session.ensure_talker_prefix()?;
        Ok(session)
    }

    /// Consumes this bundle into a single [`FullDuplexSession`].
    ///
    /// # Errors
    ///
    /// Propagates engine or cache allocation errors.
    pub fn into_session(self, cfg: FullDuplexConfig) -> Result<FullDuplexSession<B>> {
        self.create_session(cfg)
    }

    /// Total GPU + host weight footprint across AuT, Thinker, Talker, MTP, and Code2Wav in bytes.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.audio_weights.memory_bytes()
            + self.thinker_weights.memory_bytes()
            + self.talker_weights.memory_bytes()
            + self.code2wav_weights.memory_bytes()
    }

    /// Returns the loaded Thinker root config.
    #[must_use]
    pub const fn thinker_config(&self) -> &Llada3ThinkerRootConfig {
        &self.thinker_root_cfg
    }

    /// Returns the loaded Talker root config.
    #[must_use]
    pub const fn talker_config(&self) -> &Llada3TalkerRootConfig {
        &self.talker_root_cfg
    }
}

/// Active 400 ms full-duplex speech-to-speech session (`AuT -> Thinker -> Router -> Talker ->
/// Code2Wav`).
pub struct FullDuplexSession<B: Backend> {
    dev: Arc<B>,
    cfg: FullDuplexConfig,
    thinker_root_cfg: Llada3ThinkerRootConfig,
    talker_root_cfg: Llada3TalkerRootConfig,
    thinker_tokenizer: Option<Arc<Tokenizer>>,
    audio_enc: AudioEncoder<B>,
    audio_state: AuTLeft8State,
    thinker: ThinkerEngine<B>,
    thinker_cache: ThinkerCache<B>,
    protocol: DuplexProtocol,
    current_state: DuplexState,
    delegation: DelegationParser,
    router: ThinkerToTalkerRouter,
    talker: TalkerEngine<B>,
    talker_cache: TalkerCache<B>,
    code2wav: Code2WavDecoder<B>,
    code2wav_state: Code2WavStreamState<B>,
    rng: StdRng,
    utterance_epoch: Arc<AtomicU64>,
    barge_in_cancel: Arc<AtomicBool>,
    chunk_index: u64,
    utterance_frame_index: usize,
    utterance_chunk_count: usize,
    chunk_frame_index: usize,
    text_eos_sent: bool,
    utterance_active: bool,
    utterance_turn_eos: bool,
    deferred_commit_token: Option<u32>,
    pending_talker_tokens: Vec<u32>,
    pending_delegation_feedback: Vec<u32>,
    talker_chunk_start_kv: usize,
    talker_prefilled: bool,
    first_prefix_ids: Vec<u32>,
    next_prefix_ids: Vec<u32>,
    suffix_pre_feedback_ids: Vec<u32>,
    suffix_post_feedback_ids: Vec<u32>,
}

impl<B: Backend> fmt::Debug for FullDuplexSession<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FullDuplexSession")
            .field("chunk_index", &self.chunk_index)
            .field("state", &self.current_state)
            .field("epoch", &self.utterance_epoch())
            .field("thinker_pos", &self.thinker_cache.len())
            .field("talker_kv_len", &self.talker_cache.kv_len())
            .finish_non_exhaustive()
    }
}

impl<B: Backend> FullDuplexSession<B> {
    /// Returns the current duplex state (`Silence`, `Response`, `Backchannel`, `Listen`).
    #[must_use]
    pub const fn state(&self) -> DuplexState {
        self.current_state
    }

    /// Returns the current monotonic utterance epoch.
    #[must_use]
    pub fn utterance_epoch(&self) -> u64 {
        self.utterance_epoch.load(Ordering::Acquire)
    }

    /// Returns a clonable cooperative barge-in cancellation flag for external async listeners.
    #[must_use]
    pub fn cancel_handle(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.barge_in_cancel)
    }

    /// Total GPU + host weight footprint held by this session in bytes.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.audio_enc.weights().memory_bytes()
            + self.thinker.weights().memory_bytes()
            + self.talker.weights().memory_bytes()
            + self.code2wav.weights().memory_bytes()
    }

    /// Prefills initial system prompt token IDs into the Thinker KV/KDA cache before the first
    /// audio chunk arrives, chunked in `<= 64`-token batches.
    ///
    /// # Errors
    ///
    /// Propagates validation, Thinker prefill, or capacity errors.
    pub fn prefill_system_prompt(&mut self, token_ids: &[u32]) -> Result<()> {
        self.prefill_validated_tokens(token_ids, "system_prompt")
    }

    /// Injects asynchronous `<delegation>` tool/agent result tokens back into the Thinker context.
    ///
    /// When ChatML chunk framing is active, tokens are queued and spliced between `<|audio_end|>`
    /// and `<|im_end|>` on the next 400 ms user chunk (matching upstream `duplex_protocol.py`);
    /// in unframed synthetic mode, tokens are prefilled directly.
    ///
    /// # Errors
    ///
    /// Propagates validation, Thinker prefill, or capacity errors.
    pub fn inject_delegation_result(&mut self, result_token_ids: &[u32]) -> Result<()> {
        if result_token_ids.is_empty() {
            return Ok(());
        }
        let vocab_limit = self.thinker_root_cfg.vocab_size as u32;
        if let Some(&bad) = result_token_ids.iter().find(|&&id| id >= vocab_limit) {
            return Err(Llada3Error::invalid_arg(
                "delegation_result",
                format!("token_id {bad} exceeds vocab_size {vocab_limit}"),
            ));
        }
        if !self.suffix_pre_feedback_ids.is_empty() {
            self.pending_delegation_feedback
                .extend_from_slice(result_token_ids);
            Ok(())
        } else {
            self.prefill_validated_tokens(result_token_ids, "delegation_result")
        }
    }

    /// Encodes and queues human-readable `<delegation>` feedback text (prefixed with `\n`) to be
    /// injected between `<|audio_end|>` and `<|im_end|>` on the next 400 ms user chunk.
    ///
    /// # Errors
    ///
    /// Returns [`Llada3Error::InvalidArg`] if no Thinker tokenizer is loaded or encoding fails.
    pub fn inject_delegation_feedback(&mut self, feedback: &str) -> Result<()> {
        let trimmed = feedback.trim();
        if trimmed.is_empty() {
            return Ok(());
        }
        let Some(tok) = self.thinker_tokenizer.as_deref() else {
            return Err(Llada3Error::invalid_arg(
                "thinker_tokenizer",
                "thinker/tokenizer.json is not loaded in this session",
            ));
        };
        let ids = encode_plain(tok, &format!("\n{trimmed}"))?;
        self.inject_delegation_result(&ids)
    }

    fn prefill_validated_tokens(&mut self, token_ids: &[u32], field: &'static str) -> Result<()> {
        if token_ids.is_empty() {
            return Ok(());
        }
        let vocab_limit = self.thinker_root_cfg.vocab_size as u32;
        if let Some(&bad) = token_ids.iter().find(|&&id| id >= vocab_limit) {
            return Err(Llada3Error::invalid_arg(
                field,
                format!("token_id {bad} exceeds vocab_size {vocab_limit}"),
            ));
        }
        self.thinker
            .prefill_tokens_no_logits(&mut self.thinker_cache, token_ids)
    }

    /// Feeds textual output through the streaming `<delegation>...</delegation>` parser and returns
    /// any completed delegation payloads.
    #[must_use]
    pub fn feed_delegation_text(&mut self, text: &str) -> Vec<String> {
        let (_, calls) = self.delegation.push(text);
        calls
    }

    /// Immediately cancels any active speech generation (barge-in), increments `utterance_epoch`,
    /// and resets Talker / Code2Wav / Router streaming state.
    ///
    /// # Errors
    ///
    /// Propagates GPU reset errors.
    pub fn trigger_barge_in(&mut self) -> Result<u64> {
        self.barge_in_cancel.store(false, Ordering::Release);
        let new_epoch = self.utterance_epoch.fetch_add(1, Ordering::AcqRel) + 1;
        self.reset_utterance_output()?;
        Ok(new_epoch)
    }

    fn reset_utterance_output(&mut self) -> Result<()> {
        self.pending_talker_tokens.clear();
        self.utterance_frame_index = 0;
        self.utterance_chunk_count = 0;
        self.chunk_frame_index = 0;
        self.text_eos_sent = false;
        self.utterance_active = false;
        self.utterance_turn_eos = false;
        self.router.reset();
        self.talker_cache.reset();
        self.talker_prefilled = false;
        self.code2wav_state.reset(self.dev.as_ref())?;
        Ok(())
    }

    /// Runs one complete 400 ms full-duplex cycle (`6400` 16 kHz PCM samples), streaming each
    /// [`DuplexTurnEvent`] to `on_event` as soon as it is ready (Frame 0 audio is emitted
    /// immediately for lowest WebSocket TTFA, while Frames 1..N are batched into one `Code2Wav`
    /// call).
    ///
    /// # Errors
    ///
    /// Returns [`Llada3Error::InvalidArg`] on malformed PCM or propagates GPU errors.
    pub fn step_audio_chunk_400ms_stream<E>(&mut self, pcm_16k: &[f32], on_event: E) -> Result<()>
    where
        E: FnMut(DuplexTurnEvent),
    {
        let tok = self.thinker_tokenizer.clone();
        self.step_audio_chunk_400ms_streaming(
            pcm_16k,
            move |ids| decode_with_tokenizer(tok.as_deref(), ids),
            on_event,
        )
    }

    /// Runs one complete 400 ms full-duplex cycle (`6400` 16 kHz PCM samples), automatically
    /// decoding spoken text and delegation payloads when `thinker/tokenizer.json` is loaded.
    ///
    /// # Errors
    ///
    /// Returns [`Llada3Error::InvalidArg`] on malformed PCM or propagates GPU errors.
    pub fn step_audio_chunk_400ms(&mut self, pcm_16k: &[f32]) -> Result<Vec<DuplexTurnEvent>> {
        let mut events = Vec::new();
        self.step_audio_chunk_400ms_stream(pcm_16k, |ev| events.push(ev))?;
        Ok(events)
    }

    /// Runs one complete 400 ms full-duplex cycle (`6400` 16 kHz PCM samples), invoking
    /// `decode_tokens` to decode Thinker token fragments for live `<delegation>` extraction.
    ///
    /// # Errors
    ///
    /// Returns [`Llada3Error::InvalidArg`] on malformed PCM or propagates GPU errors.
    pub fn step_audio_chunk_400ms_with_decoder<F>(
        &mut self,
        pcm_16k: &[f32],
        decode_tokens: F,
    ) -> Result<Vec<DuplexTurnEvent>>
    where
        F: FnMut(&[u32]) -> String,
    {
        let mut events = Vec::new();
        self.step_audio_chunk_400ms_streaming(pcm_16k, decode_tokens, |ev| events.push(ev))?;
        Ok(events)
    }

    /// Streaming core of [`Self::step_audio_chunk_400ms`]: invokes `on_event` incrementally as
    /// each stage finishes:
    /// 1. AuT Left-8 streaming audio encoding (5 BF16 audio embeddings)
    /// 2. Optional ChatML chunk framing + Thinker prefill + chunk decode (`<= 13` tokens)
    /// 3. Duplex state machine & atomic `<listen>` barge-in enforcement (`StateChanged`,
    ///    `DelegationCall`, `BargeInCancelled`, `TextDelta` emitted immediately)
    /// 4. Talker 28L Backbone + 19L Temporal MTP + Code2Wav (`<= frames_per_chunk` 80 ms frames):
    ///    Frame 0 is decoded & emitted immediately for minimum TTFA, and remaining tail frames
    ///    (`1..frames_per_chunk`) are batched into a single `Code2Wav` pass.
    ///
    /// # Errors
    ///
    /// Returns [`Llada3Error::InvalidArg`] on malformed PCM or propagates GPU errors.
    pub fn step_audio_chunk_400ms_streaming<F, E>(
        &mut self,
        pcm_16k: &[f32],
        decode_tokens: F,
        mut on_event: E,
    ) -> Result<()>
    where
        F: FnMut(&[u32]) -> String,
        E: FnMut(DuplexTurnEvent),
    {
        if pcm_16k.len() != DUPLEX_CHUNK_SAMPLES {
            return Err(Llada3Error::invalid_arg(
                "pcm_16k",
                format!(
                    "expected {DUPLEX_CHUNK_SAMPLES} samples (400ms @ 16kHz), got {}",
                    pcm_16k.len()
                ),
            ));
        }
        let t_cycle = Instant::now();
        let prev_state = self.current_state;

        // 1. AuT Left-8 Audio Encoder
        let t_aut = Instant::now();
        let audio_embeds_bf16 = self
            .audio_enc
            .encode_chunk_400ms(pcm_16k, &mut self.audio_state)?;
        let aut_ms = t_aut.elapsed().as_secs_f64() * 1000.0;

        // 2. Single-CommandList ChatML duplex framing + Thinker prefill + chunk decode (up to
        //    MAX_DUPLEX_CHUNK_TOKENS = 13). Prepends any deferred trailing token (e.g. `<|im_end|>`
        //    from the previous chunk) to eliminate 1 full forward pass on every chunk!
        let t_thinker = Instant::now();
        let base_prefix = if self.chunk_index == 0 {
            &self.first_prefix_ids
        } else {
            &self.next_prefix_ids
        };
        let mut prefix_ids = Vec::with_capacity(
            base_prefix.len() + usize::from(self.deferred_commit_token.is_some()),
        );
        if let Some(prev_end) = self.deferred_commit_token.take() {
            prefix_ids.push(prev_end);
        }
        prefix_ids.extend_from_slice(base_prefix);

        let feedback_ids = std::mem::take(&mut self.pending_delegation_feedback);
        let mut suffix_ids = Vec::with_capacity(
            self.suffix_pre_feedback_ids.len()
                + feedback_ids.len()
                + self.suffix_post_feedback_ids.len(),
        );
        suffix_ids.extend_from_slice(&self.suffix_pre_feedback_ids);
        suffix_ids.extend_from_slice(&feedback_ids);
        suffix_ids.extend_from_slice(&self.suffix_post_feedback_ids);

        let ids = self.protocol.ids();
        let stops = [ids.im_end];
        let max_new = MAX_DUPLEX_CHUNK_TOKENS.max(self.protocol.max_text_tokens() + 3);
        let defer_commit = self.cfg.decode_mode == DecodeMode::Ar;
        let gen_out = self.thinker.generate_from_framed_audio(
            &mut self.thinker_cache,
            &prefix_ids,
            &audio_embeds_bf16,
            &suffix_ids,
            max_new,
            &stops,
            self.cfg.decode_mode,
            !defer_commit,
        )?;
        if defer_commit {
            self.deferred_commit_token = gen_out.tokens.last().copied();
        }
        let thinker_ms = t_thinker.elapsed().as_secs_f64() * 1000.0;

        // 3. Protocol state transition + atomic barge-in check
        let strict_mode = self.thinker_tokenizer.is_some();
        let (new_state, spoken_tokens, spoken_text, turn_eos) =
            match self.protocol.parse_tokens(&gen_out.tokens, decode_tokens) {
                Ok(parsed) => {
                    for payload in parsed.delegations {
                        on_event(DuplexTurnEvent::DelegationCall { payload });
                    }
                    (
                        parsed.state,
                        parsed.text_token_ids,
                        parsed.spoken_text,
                        parsed.turn_eos,
                    )
                }
                Err(_) if strict_mode => (DuplexState::Silence, Vec::new(), String::new(), false),
                Err(_) => (
                    DuplexState::Response,
                    gen_out.tokens.clone(),
                    String::new(),
                    false,
                ),
            };
        self.current_state = new_state;
        if new_state != prev_state {
            on_event(DuplexTurnEvent::StateChanged {
                from: prev_state,
                to: new_state,
            });
        }

        let external_cancel = self.barge_in_cancel.swap(false, Ordering::AcqRel);
        let barge_in =
            external_cancel || (new_state == DuplexState::Listen && self.utterance_active);
        if barge_in {
            let cancelled = self.utterance_epoch();
            let next_ep = self.trigger_barge_in()?;
            on_event(DuplexTurnEvent::BargeInCancelled {
                cancelled_epoch: cancelled,
                new_epoch: next_ep,
            });
        }

        // Route spoken Thinker tokens -> Talker text tokens (only when not cancelled)
        if !barge_in && !spoken_tokens.is_empty() {
            let mapped = self
                .router
                .map_token_ids_with_pad(&spoken_tokens, self.talker_root_cfg.tts_pad_token_id);
            self.pending_talker_tokens.extend_from_slice(&mapped);
            self.utterance_active = true;
            on_event(DuplexTurnEvent::TextDelta {
                thinker_token_ids: spoken_tokens,
                talker_token_ids: mapped,
                spoken_text,
            });
        }
        if !barge_in && matches!(new_state, DuplexState::Response | DuplexState::Backchannel) {
            self.utterance_active = true;
            if turn_eos {
                self.utterance_turn_eos = true;
            }
        }

        // 4. Talker + Code2Wav synthesis (`<= frames_per_chunk` 80 ms frames). Frame 0 is decoded
        //    via Code2Wav and streamed out immediately for minimum TTFA; frames 1..N are
        //    accumulated and decoded together in ONE batched Code2Wav pass on NAX!
        let mut talker_ms = 0.0_f64;
        let mut code2wav_ms = 0.0_f64;
        let mut frames_emitted = 0usize;

        let should_run_talker = !barge_in && self.utterance_active;
        if should_run_talker && !self.barge_in_cancel.load(Ordering::Acquire) {
            self.ensure_talker_prefix()?;
            let epoch = self.utterance_epoch();
            let num_codebooks = self.talker_root_cfg.mtp_config.num_codebooks;
            let mut tail_codes: Vec<u32> =
                Vec::with_capacity(self.cfg.frames_per_chunk.saturating_sub(1) * num_codebooks);
            let mut tail_frame_indices: Vec<usize> =
                Vec::with_capacity(self.cfg.frames_per_chunk.saturating_sub(1));

            let flush_tail = |code2wav: &mut Code2WavDecoder<B>,
                              code2wav_state: &mut Code2WavStreamState<B>,
                              tail_codes: &mut Vec<u32>,
                              tail_indices: &mut Vec<usize>,
                              code2wav_ms: &mut f64,
                              on_event: &mut E|
             -> Result<()> {
                let n = tail_indices.len();
                if n == 0 {
                    return Ok(());
                }
                let t_c2w = Instant::now();
                let pcm_batch = code2wav.decode_step(tail_codes, n, code2wav_state)?;
                *code2wav_ms += t_c2w.elapsed().as_secs_f64() * 1000.0;
                let samples_per_frame = pcm_batch.len() / n;
                for (i, &frame_index) in tail_indices.iter().enumerate() {
                    let start = i * samples_per_frame;
                    let end = if i + 1 == n {
                        pcm_batch.len()
                    } else {
                        start + samples_per_frame
                    };
                    on_event(DuplexTurnEvent::AudioFrame {
                        utterance_epoch: epoch,
                        frame_index,
                        pcm_24k: pcm_batch[start..end].to_vec(),
                    });
                }
                tail_codes.clear();
                tail_indices.clear();
                Ok(())
            };

            for slot in 0..self.cfg.frames_per_chunk {
                if self.barge_in_cancel.load(Ordering::Acquire) {
                    tail_codes.clear();
                    tail_frame_indices.clear();
                    let cancelled = self.utterance_epoch();
                    let next_ep = self.trigger_barge_in()?;
                    on_event(DuplexTurnEvent::BargeInCancelled {
                        cancelled_epoch: cancelled,
                        new_epoch: next_ep,
                    });
                    break;
                }
                let text_tok = if !self.pending_talker_tokens.is_empty() {
                    self.pending_talker_tokens.remove(0)
                } else if self.utterance_turn_eos && !self.text_eos_sent {
                    self.text_eos_sent = true;
                    self.talker_root_cfg.tts_eos_token_id
                } else {
                    self.talker_root_cfg.tts_pad_token_id
                };
                let allow_eos = self.chunk_frame_index >= 2
                    && self.text_eos_sent
                    && self.pending_talker_tokens.is_empty();
                let allow_seg = !allow_eos
                    && !self.utterance_turn_eos
                    && self.pending_talker_tokens.is_empty()
                    && self.chunk_frame_index >= 24;

                let t_tk = Instant::now();
                let frame = self.talker.decode_frame(
                    text_tok,
                    allow_eos,
                    allow_seg,
                    &self.cfg.sampling,
                    &mut self.rng,
                    &mut self.talker_cache,
                )?;
                talker_ms += t_tk.elapsed().as_secs_f64() * 1000.0;

                match frame {
                    TalkerFrameResult::Codes(codes) => {
                        let fidx = self.utterance_frame_index;
                        self.utterance_frame_index += 1;
                        self.chunk_frame_index += 1;
                        frames_emitted += 1;
                        if slot == 0 {
                            let t_c2w = Instant::now();
                            let pcm_24k =
                                self.code2wav
                                    .decode_step(&codes, 1, &mut self.code2wav_state)?;
                            code2wav_ms += t_c2w.elapsed().as_secs_f64() * 1000.0;
                            on_event(DuplexTurnEvent::AudioFrame {
                                utterance_epoch: epoch,
                                frame_index: fidx,
                                pcm_24k,
                            });
                        } else {
                            tail_codes.extend_from_slice(&codes);
                            tail_frame_indices.push(fidx);
                        }
                    }
                    TalkerFrameResult::SegmentEos => {
                        flush_tail(
                            &mut self.code2wav,
                            &mut self.code2wav_state,
                            &mut tail_codes,
                            &mut tail_frame_indices,
                            &mut code2wav_ms,
                            &mut on_event,
                        )?;
                        if self.utterance_chunk_count == 0 {
                            let anchor = self.talker_cache.kv_len().min(
                                self.talker_chunk_start_kv
                                    + self.talker_root_cfg.default_anchor_frames,
                            );
                            self.talker_cache.set_anchor_end(anchor);
                        }
                        self.utterance_chunk_count += 1;
                        if self.cfg.enable_kv_reindex && self.utterance_chunk_count >= 2 {
                            let _ = self.talker_cache.apply_kv_reindex(
                                self.dev.as_ref(),
                                self.talker.ops(),
                                self.talker_chunk_start_kv,
                                self.talker_root_cfg.default_keep_recent_frames,
                                self.talker_root_cfg.default_mtp_keep_recent_frames,
                            )?;
                        }
                        self.talker_chunk_start_kv = self.talker_cache.kv_len();
                        self.chunk_frame_index = 0;
                    }
                    TalkerFrameResult::Eos => {
                        flush_tail(
                            &mut self.code2wav,
                            &mut self.code2wav_state,
                            &mut tail_codes,
                            &mut tail_frame_indices,
                            &mut code2wav_ms,
                            &mut on_event,
                        )?;
                        self.reset_utterance_output()?;
                        break;
                    }
                }
            }

            if !tail_frame_indices.is_empty() && !self.barge_in_cancel.load(Ordering::Acquire) {
                flush_tail(
                    &mut self.code2wav,
                    &mut self.code2wav_state,
                    &mut tail_codes,
                    &mut tail_frame_indices,
                    &mut code2wav_ms,
                    &mut on_event,
                )?;
            }
        }

        let cycle_ms = t_cycle.elapsed().as_secs_f64() * 1000.0;
        let telemetry = DuplexChunkTelemetry {
            chunk_index: self.chunk_index,
            aut_ms,
            thinker_ms,
            talker_ms,
            code2wav_ms,
            cycle_ms,
            frames_emitted,
            rtf: cycle_ms / 400.0,
        };
        self.chunk_index += 1;
        on_event(DuplexTurnEvent::Telemetry(telemetry));
        Ok(())
    }

    fn resolve_speaker_codec_id(&self) -> u32 {
        let tc = &self.talker_root_cfg.talker_config;
        let raw = self
            .talker_root_cfg
            .speakers
            .get(&self.cfg.speaker)
            .or_else(|| self.talker_root_cfg.speakers.values().next())
            .map_or(tc.codec_pad_id, |s| s.id);
        // Clamp safely when running compact synthetic configs with smaller codec vocabularies.
        if (raw as usize) < tc.vocab_size {
            raw
        } else {
            tc.codec_pad_id
        }
    }

    fn ensure_talker_prefix(&mut self) -> Result<()> {
        if self.talker_prefilled {
            return Ok(());
        }
        let spk_id = self.resolve_speaker_codec_id();
        let tv = self.talker_root_cfg.talker_config.text_vocab_size;
        let role_ids: Vec<u32> = if !self.cfg.talker_role_ids.is_empty() {
            self.cfg.talker_role_ids.clone()
        } else {
            self.router
                .protocol()
                .assistant_prefix
                .iter()
                .copied()
                .filter(|&id| (id as usize) < tv)
                .collect()
        };
        let ctrl_ids: Vec<u32> = if !self.cfg.talker_ctrl_codec_ids.is_empty() {
            self.cfg.talker_ctrl_codec_ids.clone()
        } else {
            self.talker_root_cfg
                .talker_config
                .build_ctrl_codec_ids(self.cfg.language.as_deref())
        };
        self.talker.prefill_composite_header(
            &role_ids,
            &ctrl_ids,
            spk_id,
            &mut self.talker_cache,
        )?;
        self.talker_chunk_start_kv = self.talker_cache.kv_len();
        self.talker_prefilled = true;
        Ok(())
    }
}

fn encode_plain(tok: &Tokenizer, text: &str) -> Result<Vec<u32>> {
    let enc = tok.encode(text, false).map_err(|e| {
        Llada3Error::invalid_arg("thinker_tokenizer", format!("encode failed: {e}"))
    })?;
    Ok(enc.get_ids().to_vec())
}

fn decode_with_tokenizer(tok: Option<&Tokenizer>, ids: &[u32]) -> String {
    if ids.is_empty() {
        return String::new();
    }
    tok.and_then(|t| t.decode(ids, false).ok())
        .unwrap_or_default()
}

/// Stamps upstream Beijing date line (`当前日期（北京时间）：YYYY年M月D日，星期X。`) onto the
/// Thinker duplex system prompt if not already present (matching `thinker/system_prompt.py`).
fn stamp_beijing_date(prompt: &str) -> String {
    let base = prompt
        .lines()
        .filter(|line| !line.trim_start().starts_with("当前日期（北京时间）："))
        .collect::<Vec<_>>()
        .join("\n");
    let base = base.trim_end();
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
        .saturating_add(8 * 3600);
    let days = (secs / 86_400) as i64;
    let (y, m, d) = civil_from_days(days);
    // 1970-01-01 was Thursday (index 3 in Mon=0..Sun=6)
    let wd = (days + 3).rem_euclid(7) as usize;
    const WEEKDAYS: [&str; 7] = ["一", "二", "三", "四", "五", "六", "日"];
    format!(
        "{base}\n\n当前日期（北京时间）：{y}年{m}月{d}日，星期{}。",
        WEEKDAYS[wd]
    )
}

fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    (y, m as u32, d as u32)
}

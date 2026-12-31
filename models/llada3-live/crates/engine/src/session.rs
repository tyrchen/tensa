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
    time::Instant,
};

use rand::rngs::StdRng;
use serde::{Deserialize, Serialize};
use tensa_core::Backend;

use crate::{
    audio_enc::{AuTLeft8State, AudioEncoder, AudioEncoderWeights},
    code2wav::{Code2WavDecoder, Code2WavStreamState, Code2WavWeights},
    config::{
        DUPLEX_CHUNK_SAMPLES, DecodeMode, Llada3LiveRootConfig, Llada3TalkerRootConfig,
        Llada3ThinkerRootConfig, WeightPrecision, read_bounded_json, safe_join_relative,
    },
    error::{Llada3Error, Result},
    ops::{Llada3Backend, Llada3Ops},
    protocol::{DelegationParser, DuplexProtocol, DuplexState},
    router::ThinkerToTalkerRouter,
    talker::{TalkerCache, TalkerEngine, TalkerFrameResult, TalkerSamplingConfig, make_talker_rng},
    talker_weights::TalkerWeights,
    thinker::{ThinkerCache, ThinkerEngine},
    weights::ThinkerWeights,
};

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
    /// Optional fixed speaker name from `talker/config.json`.
    pub speaker: String,
}

impl Default for FullDuplexConfig {
    fn default() -> Self {
        Self {
            decode_mode: DecodeMode::Ar,
            sampling: TalkerSamplingConfig::default(),
            max_thinker_seq: 4096,
            max_talker_seq: 512,
            frames_per_chunk: 5,
            enable_kv_reindex: true,
            speaker: "default".to_owned(),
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
    /// Duplex protocol state transitioned (e.g., `Silent -> Speaking`, `Speaking -> Listening`).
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

/// Complete loaded `LLaDA3.0-Live` multi-component bundle ready to spawn [`FullDuplexSession`]s.
pub struct Llada3LiveBundle<B: Backend> {
    dev: Arc<B>,
    ops: Arc<Llada3Ops<B>>,
    thinker_root_cfg: Llada3ThinkerRootConfig,
    talker_root_cfg: Llada3TalkerRootConfig,
    audio_weights: AudioEncoderWeights<B>,
    thinker_weights: ThinkerWeights<B>,
    talker_weights: TalkerWeights<B>,
    code2wav_weights: Code2WavWeights<B>,
    router: ThinkerToTalkerRouter,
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

        let audio_weights = AudioEncoderWeights::load_from_dir(
            dev.as_ref(),
            &thinker_dir,
            thinker_root_cfg.thinker_config.audio_config.clone(),
            precision,
        )?;
        let thinker_weights = ThinkerWeights::load_from_dir(
            dev.as_ref(),
            &thinker_dir,
            thinker_root_cfg.thinker_config.text_config.clone(),
            precision,
        )?;
        let talker_weights = TalkerWeights::load_from_dir(dev.as_ref(), &talker_dir, precision)?;
        let code2wav_weights = Code2WavWeights::load_from_dir(dev.as_ref(), &talker_dir)?;
        let router = ThinkerToTalkerRouter::load_from_dir(&router_dir)?;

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
        let audio_weights = AudioEncoderWeights::synthetic(
            dev.as_ref(),
            thinker_root_cfg.thinker_config.audio_config.clone(),
            precision,
            seed,
        )?;
        let thinker_weights = ThinkerWeights::synthetic(
            dev.as_ref(),
            thinker_root_cfg.thinker_config.text_config.clone(),
            precision,
            seed.wrapping_add(1),
        )?;
        let talker_weights = TalkerWeights::synthetic(
            dev.as_ref(),
            talker_root_cfg.clone(),
            precision,
            seed.wrapping_add(2),
        )?;
        let code2wav_weights = Code2WavWeights::synthetic(
            dev.as_ref(),
            talker_root_cfg.decoder_config.clone(),
            seed.wrapping_add(3),
        )?;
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
        })
    }

    /// Consumes this bundle into an active stateful [`FullDuplexSession`].
    ///
    /// # Errors
    ///
    /// Propagates engine or cache allocation errors.
    pub fn into_session(self, cfg: FullDuplexConfig) -> Result<FullDuplexSession<B>> {
        let left_ctx = self.thinker_root_cfg.duplex.audio_left_context_chunks;
        let audio_enc = AudioEncoder::new(
            Arc::clone(&self.dev),
            Arc::clone(&self.ops),
            self.audio_weights,
            left_ctx,
        )?;
        let audio_state = AuTLeft8State::new(left_ctx);

        let thinker = ThinkerEngine::new(
            Arc::clone(&self.dev),
            Arc::clone(&self.ops),
            self.thinker_weights,
            64,
        )?;
        let thinker_cache = thinker.new_cache(cfg.max_thinker_seq)?;

        let talker = TalkerEngine::new(
            Arc::clone(&self.dev),
            Arc::clone(&self.ops),
            self.talker_weights,
            32,
        )?;
        let talker_cache = talker.create_cache(cfg.max_talker_seq)?;

        let code2wav = Code2WavDecoder::new(
            Arc::clone(&self.dev),
            Arc::clone(&self.ops),
            self.code2wav_weights,
            cfg.frames_per_chunk.max(1),
        )?;
        let code2wav_state = code2wav.create_state()?;

        let protocol = DuplexProtocol::new(
            &self.thinker_root_cfg.duplex.protocol,
            self.thinker_root_cfg.audio_token_id,
        );
        let rng = make_talker_rng(cfg.sampling.seed);

        let mut session = FullDuplexSession {
            dev: self.dev,
            cfg,
            thinker_root_cfg: self.thinker_root_cfg,
            talker_root_cfg: self.talker_root_cfg,
            audio_enc,
            audio_state,
            thinker,
            thinker_cache,
            protocol,
            current_state: DuplexState::Silence,
            delegation: DelegationParser::default(),
            router: self.router,
            talker,
            talker_cache,
            code2wav,
            code2wav_state,
            rng,
            utterance_epoch: Arc::new(AtomicU64::new(1)),
            barge_in_cancel: Arc::new(AtomicBool::new(false)),
            chunk_index: 0,
            utterance_frame_index: 0,
            pending_talker_tokens: Vec::new(),
            talker_chunk_start_kv: 0,
            talker_prefilled: false,
        };
        session.ensure_talker_prefix()?;
        Ok(session)
    }
}

impl<B: Backend> Llada3LiveBundle<B> {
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
    pending_talker_tokens: Vec<u32>,
    talker_chunk_start_kv: usize,
    talker_prefilled: bool,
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
    /// audio chunk arrives.
    ///
    /// # Errors
    ///
    /// Propagates Thinker prefill or capacity errors.
    pub fn prefill_system_prompt(&mut self, token_ids: &[u32]) -> Result<()> {
        if token_ids.is_empty() {
            return Ok(());
        }
        let embeds = self.thinker.embed_tokens(token_ids)?;
        let _ = self
            .thinker
            .prefill_embeds(&mut self.thinker_cache, &embeds, token_ids.len())?;
        Ok(())
    }

    /// Injects asynchronous `<delegation>` tool/agent result tokens back into the Thinker context.
    ///
    /// # Errors
    ///
    /// Propagates Thinker prefill or capacity errors.
    pub fn inject_delegation_result(&mut self, result_token_ids: &[u32]) -> Result<()> {
        if result_token_ids.is_empty() {
            return Ok(());
        }
        let embeds = self.thinker.embed_tokens(result_token_ids)?;
        let _ = self.thinker.prefill_embeds(
            &mut self.thinker_cache,
            &embeds,
            result_token_ids.len(),
        )?;
        Ok(())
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
        self.barge_in_cancel.store(true, Ordering::Release);
        let new_epoch = self.utterance_epoch.fetch_add(1, Ordering::AcqRel) + 1;
        self.pending_talker_tokens.clear();
        self.utterance_frame_index = 0;
        self.router.reset();
        self.talker_cache.reset();
        self.talker_prefilled = false;
        self.code2wav_state.reset(self.dev.as_ref())?;
        Ok(new_epoch)
    }

    /// Runs one complete 400 ms full-duplex cycle (`6400` 16 kHz PCM samples):
    /// 1. AuT Left-8 streaming audio encoding (5 BF16 audio embeddings)
    /// 2. Thinker prefill + chunk decode (`<= max_text_tokens` tokens)
    /// 3. Duplex state machine & `<listen>` barge-in enforcement
    /// 4. Talker 28L Backbone + 19L Temporal MTP + Code2Wav (`<= frames_per_chunk` 80 ms frames)
    ///
    /// # Errors
    ///
    /// Returns [`Llada3Error::InvalidArg`] on malformed PCM or propagates GPU errors.
    pub fn step_audio_chunk_400ms(&mut self, pcm_16k: &[f32]) -> Result<Vec<DuplexTurnEvent>> {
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
        let mut events = Vec::new();
        let prev_state = self.current_state;

        // 1. AuT Left-8 Audio Encoder
        let t_aut = Instant::now();
        let audio_embeds_bf16 = self
            .audio_enc
            .encode_chunk_400ms(pcm_16k, &mut self.audio_state)?;
        let aut_ms = t_aut.elapsed().as_secs_f64() * 1000.0;

        // 2. Thinker prefill + chunk decode (1 state + up to `max_text_tokens` + `<|im_end|>`)
        let t_thinker = Instant::now();
        let n_audio_tokens = audio_embeds_bf16.len()
            / (self.thinker_root_cfg.thinker_config.text_config.hidden_size * 2);
        let ids = self.protocol.ids();
        let stops = [ids.im_end];
        let max_new = self.protocol.max_text_tokens() + 2;
        let gen_out = self.thinker.generate_from_embeds(
            &mut self.thinker_cache,
            &audio_embeds_bf16,
            n_audio_tokens,
            max_new,
            &stops,
            self.cfg.decode_mode,
        )?;
        let thinker_ms = t_thinker.elapsed().as_secs_f64() * 1000.0;

        // 3. Protocol state transition + barge-in check (gracefully falls back to Response when
        //    synthetic random weights emit a non-control leading token)
        let (new_state, spoken_tokens, turn_eos) = match self
            .protocol
            .parse_tokens(&gen_out.tokens, |_| String::new())
        {
            Ok(parsed) => {
                for payload in parsed.delegations {
                    events.push(DuplexTurnEvent::DelegationCall { payload });
                }
                (parsed.state, parsed.text_token_ids, parsed.turn_eos)
            }
            Err(_) => (DuplexState::Response, gen_out.tokens.clone(), false),
        };
        self.current_state = new_state;
        if new_state != prev_state {
            events.push(DuplexTurnEvent::StateChanged {
                from: prev_state,
                to: new_state,
            });
        }

        let barge_in = new_state == DuplexState::Listen;
        if barge_in || self.barge_in_cancel.load(Ordering::Acquire) {
            let cancelled = self.utterance_epoch();
            let next_ep = self.trigger_barge_in()?;
            self.barge_in_cancel.store(false, Ordering::Release);
            events.push(DuplexTurnEvent::BargeInCancelled {
                cancelled_epoch: cancelled,
                new_epoch: next_ep,
            });
        }

        // Route spoken Thinker tokens -> Talker text tokens
        if !spoken_tokens.is_empty() {
            let mapped = self
                .router
                .map_token_ids_with_pad(&spoken_tokens, self.talker_root_cfg.tts_pad_token_id);
            self.pending_talker_tokens.extend_from_slice(&mapped);
            events.push(DuplexTurnEvent::TextDelta {
                thinker_token_ids: spoken_tokens,
                talker_token_ids: mapped,
            });
        }

        // 4. Talker + Code2Wav synthesis (`<= frames_per_chunk` 80 ms frames)
        let mut talker_ms = 0.0_f64;
        let mut code2wav_ms = 0.0_f64;
        let mut frames_emitted = 0usize;

        let allows_speech = matches!(new_state, DuplexState::Response | DuplexState::Backchannel);
        if allows_speech && !self.barge_in_cancel.load(Ordering::Acquire) {
            self.ensure_talker_prefix()?;
            let epoch = self.utterance_epoch();
            for _ in 0..self.cfg.frames_per_chunk {
                if self.barge_in_cancel.load(Ordering::Acquire) {
                    break;
                }
                let text_tok = if !self.pending_talker_tokens.is_empty() {
                    self.pending_talker_tokens.remove(0)
                } else {
                    self.talker_root_cfg.tts_pad_token_id
                };
                let allow_eos = turn_eos && self.pending_talker_tokens.is_empty();
                let allow_seg = !allow_eos && self.utterance_frame_index >= 8;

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
                        let t_c2w = Instant::now();
                        let pcm_24k =
                            self.code2wav
                                .decode_step(&codes, 1, &mut self.code2wav_state)?;
                        code2wav_ms += t_c2w.elapsed().as_secs_f64() * 1000.0;
                        events.push(DuplexTurnEvent::AudioFrame {
                            utterance_epoch: epoch,
                            frame_index: self.utterance_frame_index,
                            pcm_24k,
                        });
                        self.utterance_frame_index += 1;
                        frames_emitted += 1;
                    }
                    TalkerFrameResult::SegmentEos => {
                        if self.cfg.enable_kv_reindex {
                            let _ = self.talker_cache.apply_kv_reindex(
                                self.dev.as_ref(),
                                self.talker.ops(),
                                self.talker_chunk_start_kv,
                                self.talker_root_cfg.default_keep_recent_frames,
                                self.talker_root_cfg.default_mtp_keep_recent_frames,
                            )?;
                            self.talker_chunk_start_kv = self.talker_cache.kv_len();
                        }
                    }
                    TalkerFrameResult::Eos => {
                        break;
                    }
                }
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
        events.push(DuplexTurnEvent::Telemetry(telemetry));
        Ok(events)
    }

    fn ensure_talker_prefix(&mut self) -> Result<()> {
        if self.talker_prefilled {
            return Ok(());
        }
        let prefix_ids = [
            self.talker_root_cfg.tts_bos_token_id,
            self.talker_root_cfg.tts_pad_token_id,
        ];
        self.talker
            .prefill_prefix(&prefix_ids, &mut self.talker_cache)?;
        self.talker_chunk_start_kv = self.talker_cache.kv_len();
        self.talker_prefilled = true;
        Ok(())
    }
}

//! High-level [`TranscribeEngine`] facade providing single-mode transcription, CutDesk-ready
//! single-encode dual (`verbatim` + `clean` + filler diff) transcription, and Decoder-free forced
//! alignment (`clade:DES-405`, `clade:RFC-72`).

use std::{path::Path, sync::Arc, time::Instant};

use thiserror::Error;
use tokenizers::Tokenizer;

use crate::{
    core::{
        AlignResult, AlignmentParams, CoreError, DualTranscribeResult, Language, MelConfig,
        Precision, SAMPLE_RATE, TranscribeMetrics, TranscribeOptions, TranscribeResult,
        TranscriptMode, WordTimestamp, align::normalize_for_alignment, align_words_single_chunk,
        decode_audio_bytes, decode_audio_file, diff_verbatim_clean, extract_filler_spans,
        extract_log_mel, is_cjk_or_kana_script, split_audio_chunks_energy,
    },
    engine::{
        config::ModelConfig,
        hub,
        lora_train::{AsrLoraInfo, AsrTrainingSample},
        model::CohereAsrModel,
    },
    metal_runtime::{DeviceContext, MetalError},
};

/// Default lightweight 456M Apache-2.0 model (`CohereLabs/cohere-transcribe-2.0-nano`).
pub const NANO_MODEL: &str = "CohereLabs/cohere-transcribe-2.0-nano";
/// Full 2B Apache-2.0 model (`CohereLabs/cohere-transcribe-2.0`).
pub const FULL_MODEL: &str = "CohereLabs/cohere-transcribe-2.0";
/// Default model ID used by [`EngineConfig::default`].
pub const DEFAULT_MODEL: &str = NANO_MODEL;

/// Errors returned by [`TranscribeEngine`].
#[derive(Debug, Error)]
pub enum EngineError {
    /// Core audio/alignment error.
    #[error(transparent)]
    Core(#[from] CoreError),
    /// Apple Metal 4 runtime error.
    #[error(transparent)]
    Metal(#[from] MetalError),
    /// Configuration parsing error.
    #[error("config error: {0}")]
    Config(String),
    /// Tokenizer error.
    #[error("tokenizer error: {0}")]
    Tokenizer(String),
    /// Hugging Face Hub download/cache error.
    #[error("hub error: {0}")]
    Hub(String),
    /// I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

impl From<tensa_core::BackendError> for EngineError {
    fn from(err: tensa_core::BackendError) -> Self {
        Self::Metal(MetalError::from(err))
    }
}

/// Configuration for initializing [`TranscribeEngine`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct EngineConfig {
    /// Hugging Face model ID (`nano`, `full`, or `org/repo`) or local directory path.
    pub model: String,
    /// Weight precision (`Bf16` recommended for Nano ~1.1 GiB, `Q4`/`Q8` for 2B Full).
    pub precision: Precision,
    /// Show terminal progress bars when downloading weights.
    pub show_progress: bool,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            model: DEFAULT_MODEL.to_owned(),
            precision: Precision::Bf16,
            show_progress: true,
        }
    }
}

impl EngineConfig {
    /// Sets the model shorthand (`"nano"`, `"full"`), Hugging Face repo ID, or local path.
    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        let raw = model.into();
        self.model = match raw.trim().to_ascii_lowercase().as_str() {
            "nano" | "cohere-transcribe-2.0-nano" => NANO_MODEL.to_owned(),
            "full" | "2b" | "cohere-transcribe-2.0" => FULL_MODEL.to_owned(),
            _ => raw,
        };
        self
    }

    /// Sets weight precision (`bf16`, `q8`, or `q4`).
    #[must_use]
    pub const fn with_precision(mut self, precision: Precision) -> Self {
        self.precision = precision;
        self
    }

    /// Controls progress bar output during Hugging Face downloads.
    #[must_use]
    pub const fn with_progress(mut self, show: bool) -> Self {
        self.show_progress = show;
        self
    }
}

/// Primary Apple Metal 4 ASR + Alignment engine facade.
pub struct TranscribeEngine {
    model: CohereAsrModel,
    tokenizer: Tokenizer,
    align_tokenizer: Tokenizer,
    mel_cfg: MelConfig,
    align_params: AlignmentParams,
    model_id: String,
}

impl std::fmt::Debug for TranscribeEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TranscribeEngine")
            .field("model_id", &self.model_id)
            .field("model", &self.model)
            .finish()
    }
}

impl TranscribeEngine {
    /// Loads a model from Hugging Face Hub (auto-resolving `~/.cache/huggingface/hub` or
    /// downloading with resumable Range requests).
    ///
    /// # Errors
    /// Returns [`EngineError`] on download, config, tokenizer, or Metal load failure.
    pub async fn from_pretrained(cfg: EngineConfig) -> Result<Self, EngineError> {
        let dir = hub::ensure_model(&cfg.model, cfg.show_progress).await?;
        Self::from_local(&dir, cfg)
    }

    /// Loads a model directly from a local directory without network access.
    ///
    /// # Errors
    /// Returns [`EngineError`] on missing files or Metal initialization error.
    pub fn from_local(model_dir: &Path, cfg: EngineConfig) -> Result<Self, EngineError> {
        let model_cfg = ModelConfig::load_from_dir(model_dir)?;
        let (mel_cfg, align_params) = model_cfg.load_processor_params(model_dir);
        let (tokenizer, align_tokenizer) = Self::load_tokenizers(model_dir)?;
        let model = CohereAsrModel::load(model_dir, model_cfg, cfg.precision)?;
        Ok(Self {
            model,
            tokenizer,
            align_tokenizer,
            mel_cfg,
            align_params,
            model_id: cfg.model,
        })
    }

    /// Loads a model directly from a local directory onto a shared [`DeviceContext`].
    ///
    /// # Errors
    /// Returns [`EngineError`] on missing files or GPU initialization error.
    pub fn from_local_on(
        shared_ctx: Arc<DeviceContext>,
        model_dir: &Path,
        cfg: EngineConfig,
    ) -> Result<Self, EngineError> {
        let model_cfg = ModelConfig::load_from_dir(model_dir)?;
        let (mel_cfg, align_params) = model_cfg.load_processor_params(model_dir);
        let (tokenizer, align_tokenizer) = Self::load_tokenizers(model_dir)?;
        let model = CohereAsrModel::load_on(shared_ctx, model_dir, model_cfg, cfg.precision)?;
        Ok(Self {
            model,
            tokenizer,
            align_tokenizer,
            mel_cfg,
            align_params,
            model_id: cfg.model,
        })
    }

    fn load_tokenizers(model_dir: &Path) -> Result<(Tokenizer, Tokenizer), EngineError> {
        let tok_path = model_dir.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tok_path).map_err(|e| {
            EngineError::Tokenizer(format!("failed to load {}: {e}", tok_path.display()))
        })?;

        let align_tok_path = model_dir.join("alignment_tokenizer/tokenizer.json");
        let align_tokenizer = Tokenizer::from_file(&align_tok_path).map_err(|e| {
            EngineError::Tokenizer(format!("failed to load {}: {e}", align_tok_path.display()))
        })?;
        Ok((tokenizer, align_tokenizer))
    }

    /// Model identifier.
    #[must_use]
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    /// GPU device name.
    #[must_use]
    pub fn device_name(&self) -> String {
        self.model.device_name()
    }

    /// Active weight precision.
    #[must_use]
    pub const fn precision(&self) -> Precision {
        self.model.precision()
    }

    /// Embedded AOT `.metallib` size in KiB.
    #[must_use]
    pub fn aot_metallib_kb(&self) -> usize {
        self.model.aot_metallib_kb()
    }

    /// Resident GPU memory in MiB.
    #[must_use]
    pub fn residency_mib(&self) -> u64 {
        self.model.residency_mib()
    }

    /// Resident GPU memory in bytes.
    #[must_use]
    pub fn residency_bytes(&self) -> u64 {
        self.model.residency_bytes()
    }

    /// Underlying shared [`DeviceContext`].
    #[must_use]
    pub fn shared_ctx(&self) -> Arc<DeviceContext> {
        self.model.shared_ctx()
    }

    /// Initial cold model load time in milliseconds.
    #[must_use]
    pub const fn load_ms(&self) -> f64 {
        self.model.load_ms()
    }

    /// Decoder `(hidden_size, vocab_size)` dimensions for LM-Head LoRA training.
    #[must_use]
    pub const fn decoder_dims(&self) -> (usize, usize) {
        (
            self.model.config().decoder_config.hidden_size,
            self.model.config().decoder_config.vocab_size,
        )
    }

    /// Fuses a BLAKE3-verified Cohere ASR LM-Head LoRA adapter directly into the GPU `lm_head`
    /// matrix with zero inference latency overhead.
    ///
    /// # Errors
    /// Returns [`EngineError`] if adapter loading, verification, or fusion fails.
    pub fn apply_lora(&mut self, adapter_dir: &Path) -> Result<AsrLoraInfo, EngineError> {
        self.model.apply_lm_head_lora(adapter_dir)
    }

    /// Encodes one audio clip and runs a single teacher-forcing decoder pass to extract supervised
    /// `(hidden_states, base_logits, target_ids)` for [`crate::engine::AsrLoraTrainer`].
    ///
    /// # Errors
    /// Returns [`EngineError`] on audio decode, tokenization, or GPU forward errors.
    pub fn extract_training_sample(
        &mut self,
        audio_path: impl AsRef<Path>,
        transcript: &str,
        language: Language,
        mode: TranscriptMode,
    ) -> Result<AsrTrainingSample, EngineError> {
        let samples = decode_audio_file(audio_path.as_ref())?;
        let mel = extract_log_mel(&samples, &self.mel_cfg, 0.0)?;
        let _enc = self.model.encode_chunk(&mel, false)?;

        let prompt_ids = self.build_prompt_ids(language, mode)?;
        let enc_text = self
            .tokenizer
            .encode(transcript.trim(), false)
            .map_err(|e| EngineError::Tokenizer(e.to_string()))?;
        let text_ids = enc_text.get_ids();
        if text_ids.is_empty() {
            return Err(EngineError::Config(
                "transcript tokenized to 0 tokens".to_owned(),
            ));
        }

        // Input sequence: [prompt_0 .. prompt_{P-1}, tok_0 .. tok_{T-1}]
        // At index P-1 (last prompt token), target is tok_0; ...; at index P+T-1 (last text
        // token), target is EOS.
        let prompt_len = prompt_ids.len();
        let mut input_ids = Vec::with_capacity(prompt_len + text_ids.len());
        input_ids.extend_from_slice(&prompt_ids);
        input_ids.extend_from_slice(text_ids);

        let mut target_ids = Vec::with_capacity(text_ids.len() + 1);
        target_ids.extend_from_slice(text_ids);
        target_ids.push(self.model.config().eos_token_id);

        let (all_hidden, all_logits) = self
            .model
            .extract_decoder_teacher_forcing_states(&input_ids)?;
        let (d, v) = self.decoder_dims();
        let start = prompt_len - 1;
        let hidden_states = all_hidden[start * d..].to_vec();
        let base_logits = all_logits[start * v..].to_vec();

        Ok(AsrTrainingSample {
            hidden_states,
            base_logits,
            target_ids,
            hidden_size: d,
            vocab_size: v,
        })
    }

    /// Builds the exact 6-token decoder prompt matching `chat_template.jinja` +
    /// `decoder_start_token_id`: `[▁, <|startofcontext|>, <|startoftranscript|>, <|pnc|>,
    /// <|verbatim|clean|>, <|lang|unklang|>]`.
    ///
    /// # Errors
    /// Returns [`EngineError::Tokenizer`] if any required special token is missing.
    pub fn build_prompt_ids(
        &self,
        language: Language,
        mode: TranscriptMode,
    ) -> Result<Vec<u32>, EngineError> {
        let slots = [
            "<|startofcontext|>",
            "<|startoftranscript|>",
            "<|pnc|>",
            match mode {
                TranscriptMode::Verbatim => "<|verbatim|>",
                TranscriptMode::Clean => "<|clean|>",
            },
        ];
        let lang_tok = format!("<|{}|>", language.prompt_code());

        let mut ids = Vec::with_capacity(6);
        ids.push(self.model.config().decoder_start_token_id);
        for tok in slots {
            let id = self
                .tokenizer
                .token_to_id(tok)
                .ok_or_else(|| EngineError::Tokenizer(format!("missing special token {tok}")))?;
            ids.push(id);
        }
        let lang_id = self
            .tokenizer
            .token_to_id(&lang_tok)
            .ok_or_else(|| EngineError::Tokenizer(format!("missing language token {lang_tok}")))?;
        ids.push(lang_id);
        Ok(ids)
    }

    /// Decodes an audio file (WAV/MP3/FLAC/OGG/M4A) and transcribes it.
    ///
    /// # Errors
    /// Returns [`EngineError`] on audio decode or inference failure.
    pub fn transcribe_file(
        &mut self,
        path: impl AsRef<Path>,
        opts: &TranscribeOptions,
    ) -> Result<TranscribeResult, EngineError> {
        let t_start = Instant::now();
        let samples = decode_audio_file(path.as_ref())?;
        let decode_ms = t_start.elapsed().as_secs_f64() * 1000.0;
        let mut res = self.transcribe_samples_16k(&samples, opts)?;
        res.metrics.frontend_ms += decode_ms;
        res.metrics.total_ms += decode_ms;
        if res.metrics.total_ms > 0.0 {
            res.metrics.realtime_factor =
                res.metrics.audio_duration_s / (res.metrics.total_ms / 1000.0);
        }
        Ok(res)
    }

    /// Decodes audio bytes and transcribes them.
    ///
    /// # Errors
    /// Returns [`EngineError`] on audio decode or inference failure.
    pub fn transcribe_bytes(
        &mut self,
        bytes: &[u8],
        ext_hint: Option<&str>,
        opts: &TranscribeOptions,
    ) -> Result<TranscribeResult, EngineError> {
        let t_start = Instant::now();
        let samples = decode_audio_bytes(bytes, ext_hint)?;
        let decode_ms = t_start.elapsed().as_secs_f64() * 1000.0;
        let mut res = self.transcribe_samples_16k(&samples, opts)?;
        res.metrics.frontend_ms += decode_ms;
        res.metrics.total_ms += decode_ms;
        if res.metrics.total_ms > 0.0 {
            res.metrics.realtime_factor =
                res.metrics.audio_duration_s / (res.metrics.total_ms / 1000.0);
        }
        Ok(res)
    }

    /// Transcribes mono 16 kHz `f32` PCM samples.
    ///
    /// # Errors
    /// Returns [`EngineError`] on empty audio or Metal inference failure.
    pub fn transcribe_samples_16k(
        &mut self,
        samples: &[f32],
        opts: &TranscribeOptions,
    ) -> Result<TranscribeResult, EngineError> {
        let t_total = Instant::now();
        let audio_duration_s = samples.len() as f64 / f64::from(SAMPLE_RATE);
        let chunks = split_audio_chunks_energy(samples, &self.mel_cfg);
        let prompt_ids = self.build_prompt_ids(opts.language, opts.mode)?;

        let mut chunk_texts = Vec::with_capacity(chunks.len());
        let mut all_words = Vec::new();
        let mut warnings = Vec::new();
        let mut frontend_ms = 0.0_f64;
        let mut encoder_ms = 0.0_f64;
        let mut decoder_ms = 0.0_f64;
        let mut align_ms = 0.0_f64;
        let mut total_tokens = 0usize;

        for chunk in &chunks {
            let tf = Instant::now();
            let mel = extract_log_mel(&chunk.samples, &self.mel_cfg, opts.dither)?;
            frontend_ms += tf.elapsed().as_secs_f64() * 1000.0;

            let enc = self.model.encode_chunk(&mel, opts.timestamps)?;
            encoder_ms += enc.encoder_ms;

            let dec = self.model.decode_cached(
                &prompt_ids,
                opts.max_new_tokens,
                opts.temperature,
                None,
            )?;
            decoder_ms += dec.decoder_ms;
            total_tokens += dec.token_ids.len();

            let text = self.decode_tokens(&dec.token_ids)?;
            if opts.timestamps
                && !text.is_empty()
                && let Some(ref ctc_logits) = enc.ctc_logits
            {
                let ta = Instant::now();
                let (words, warn) = self.align_chunk_text(
                    &text,
                    opts.language,
                    ctc_logits,
                    enc.valid_enc_frames,
                    enc.boundary_logits.as_deref(),
                    enc.valid_mel_frames,
                    chunk.start_s(),
                )?;
                align_ms += ta.elapsed().as_secs_f64() * 1000.0;
                all_words.extend(words);
                if let Some(w) = warn {
                    warnings.push(w);
                }
            }
            if !text.is_empty() {
                chunk_texts.push(text);
            }
        }

        let joined = join_chunk_texts(&chunk_texts, opts.language);
        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        let decode_tps = if decoder_ms > 0.0 {
            total_tokens as f64 / (decoder_ms / 1000.0)
        } else {
            0.0
        };
        let rtf = if total_ms > 0.0 {
            audio_duration_s / (total_ms / 1000.0)
        } else {
            0.0
        };

        Ok(TranscribeResult {
            text: joined,
            mode: opts.mode,
            language: opts.language,
            words: all_words,
            unaligned_words: Vec::new(),
            alignment_warning: (!warnings.is_empty()).then(|| warnings.join("; ")),
            metrics: TranscribeMetrics {
                audio_duration_s,
                num_chunks: chunks.len(),
                frontend_ms,
                encoder_ms,
                decoder_ms,
                align_ms,
                total_ms,
                output_tokens: total_tokens,
                decode_tokens_per_sec: decode_tps,
                realtime_factor: rtf,
                precision: self.precision().as_str().to_owned(),
            },
        })
    }

    /// **Single-encode, dual-decode (`verbatim` + `clean`)** transcription with automatic
    /// filler/disfluency timestamp diffing — purpose-built for CutDesk (`clade:RFC-72`).
    ///
    /// Runs the 24-layer FastConformer Encoder **once** per chunk, then decodes both `verbatim`
    /// and `clean` against the exact same static Cross-Attention KV cache, aligns word timestamps
    /// to `verbatim`, and computes removable filler spans.
    ///
    /// # Errors
    /// Returns [`EngineError`] on audio decode or Metal inference failure.
    pub fn transcribe_dual_file(
        &mut self,
        path: impl AsRef<Path>,
        language: Language,
        timestamps: bool,
    ) -> Result<DualTranscribeResult, EngineError> {
        let samples = decode_audio_file(path.as_ref())?;
        self.transcribe_dual_samples_16k(&samples, language, timestamps)
    }

    /// Single-encode, dual-decode on decoded audio bytes.
    ///
    /// # Errors
    /// Returns [`EngineError`] on audio decode or Metal inference failure.
    pub fn transcribe_dual_bytes(
        &mut self,
        bytes: &[u8],
        ext_hint: Option<&str>,
        language: Language,
        timestamps: bool,
    ) -> Result<DualTranscribeResult, EngineError> {
        let samples = decode_audio_bytes(bytes, ext_hint)?;
        self.transcribe_dual_samples_16k(&samples, language, timestamps)
    }

    /// Single-encode, dual-decode on mono 16 kHz `f32` PCM samples.
    ///
    /// # Errors
    /// Returns [`EngineError`] on empty audio or Metal inference failure.
    pub fn transcribe_dual_samples_16k(
        &mut self,
        samples: &[f32],
        language: Language,
        timestamps: bool,
    ) -> Result<DualTranscribeResult, EngineError> {
        let t_total = Instant::now();
        let audio_duration_s = samples.len() as f64 / f64::from(SAMPLE_RATE);
        let chunks = split_audio_chunks_energy(samples, &self.mel_cfg);
        let prompt_v = self.build_prompt_ids(language, TranscriptMode::Verbatim)?;
        let prompt_c = self.build_prompt_ids(language, TranscriptMode::Clean)?;

        let mut v_texts = Vec::with_capacity(chunks.len());
        let mut c_texts = Vec::with_capacity(chunks.len());
        let mut all_words = Vec::new();
        let mut warnings = Vec::new();
        let mut frontend_ms = 0.0_f64;
        let mut encoder_ms = 0.0_f64;
        let mut decoder_ms = 0.0_f64;
        let mut align_ms = 0.0_f64;
        let mut total_tokens = 0usize;

        for chunk in &chunks {
            let tf = Instant::now();
            let mel = extract_log_mel(&chunk.samples, &self.mel_cfg, 0.0)?;
            frontend_ms += tf.elapsed().as_secs_f64() * 1000.0;

            // Single encoder pass + lockstep B=2 dual decode (verbatim + clean read weights ONCE!)
            let enc = self.model.encode_chunk(&mel, timestamps)?;
            encoder_ms += enc.encoder_ms;

            let (dec_v, dec_c) = self
                .model
                .decode_cached_dual(&prompt_v, &prompt_c, 512, 0.0)?;
            decoder_ms += dec_v.decoder_ms + dec_c.decoder_ms;
            total_tokens += dec_v.token_ids.len() + dec_c.token_ids.len();

            let text_v = self.decode_tokens(&dec_v.token_ids)?;
            let text_c = self.decode_tokens(&dec_c.token_ids)?;

            if timestamps
                && !text_v.is_empty()
                && let Some(ref ctc_logits) = enc.ctc_logits
            {
                let ta = Instant::now();
                let (words, warn) = self.align_chunk_text(
                    &text_v,
                    language,
                    ctc_logits,
                    enc.valid_enc_frames,
                    enc.boundary_logits.as_deref(),
                    enc.valid_mel_frames,
                    chunk.start_s(),
                )?;
                align_ms += ta.elapsed().as_secs_f64() * 1000.0;
                all_words.extend(words);
                if let Some(w) = warn {
                    warnings.push(w);
                }
            }
            if !text_v.is_empty() {
                v_texts.push(text_v);
            }
            if !text_c.is_empty() {
                c_texts.push(text_c);
            }
        }

        let verbatim = join_chunk_texts(&v_texts, language);
        let clean = join_chunk_texts(&c_texts, language);
        let no_space = language.is_no_space()
            || (language == Language::Auto && is_cjk_or_kana_script(&verbatim));
        let diff = diff_verbatim_clean(&all_words, &verbatim, &clean);
        let fillers = extract_filler_spans(&diff, no_space);

        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        let decode_tps = if decoder_ms > 0.0 {
            total_tokens as f64 / (decoder_ms / 1000.0)
        } else {
            0.0
        };
        let rtf = if total_ms > 0.0 {
            audio_duration_s / (total_ms / 1000.0)
        } else {
            0.0
        };

        Ok(DualTranscribeResult {
            verbatim,
            clean,
            language,
            words: all_words,
            diff,
            fillers,
            alignment_warning: (!warnings.is_empty()).then(|| warnings.join("; ")),
            metrics: TranscribeMetrics {
                audio_duration_s,
                num_chunks: chunks.len(),
                frontend_ms,
                encoder_ms,
                decoder_ms,
                align_ms,
                total_ms,
                output_tokens: total_tokens,
                decode_tokens_per_sec: decode_tps,
                realtime_factor: rtf,
                precision: self.precision().as_str().to_owned(),
            },
        })
    }

    /// **Decoder-free forced alignment**: runs only the FastConformer Encoder + Alignment Heads
    /// (zero decoder steps!) to time a caller-supplied reference transcript against an audio file.
    ///
    /// # Errors
    /// Returns [`EngineError`] on decode or Metal failure.
    pub fn align_file(
        &mut self,
        path: impl AsRef<Path>,
        reference_text: &str,
        language: Language,
    ) -> Result<AlignResult, EngineError> {
        let samples = decode_audio_file(path.as_ref())?;
        self.align_samples_16k(&samples, reference_text, language)
    }

    /// Decoder-free forced alignment on encoded audio bytes.
    ///
    /// # Errors
    /// Returns [`EngineError`] on decode or Metal failure.
    pub fn align_bytes(
        &mut self,
        bytes: &[u8],
        ext_hint: Option<&str>,
        reference_text: &str,
        language: Language,
    ) -> Result<AlignResult, EngineError> {
        let samples = decode_audio_bytes(bytes, ext_hint)?;
        self.align_samples_16k(&samples, reference_text, language)
    }

    /// Decoder-free forced alignment on mono 16 kHz `f32` PCM samples.
    ///
    /// # Errors
    /// Returns [`EngineError`] on empty audio or Metal failure.
    pub fn align_samples_16k(
        &mut self,
        samples: &[f32],
        reference_text: &str,
        language: Language,
    ) -> Result<AlignResult, EngineError> {
        let t_total = Instant::now();
        let audio_duration_s = samples.len() as f64 / f64::from(SAMPLE_RATE);
        let chunks = split_audio_chunks_energy(samples, &self.mel_cfg);

        let mut frontend_ms = 0.0_f64;
        let mut encoder_ms = 0.0_f64;
        let mut concat_ctc = Vec::new();
        let mut concat_wb = Vec::new();
        let mut total_enc_frames = 0usize;
        let mut total_mel_frames = 0usize;

        for chunk in &chunks {
            let tf = Instant::now();
            let mel = extract_log_mel(&chunk.samples, &self.mel_cfg, 0.0)?;
            frontend_ms += tf.elapsed().as_secs_f64() * 1000.0;

            let enc = self.model.encode_chunk(&mel, true)?;
            encoder_ms += enc.encoder_ms;
            if let Some(ctc) = enc.ctc_logits {
                concat_ctc.extend_from_slice(&ctc);
                total_enc_frames += enc.valid_enc_frames;
            }
            if let Some(wb) = enc.boundary_logits {
                concat_wb.extend_from_slice(&wb);
                total_mel_frames += enc.valid_mel_frames;
            }
        }

        let ta = Instant::now();
        let (words, warn) = self.align_chunk_text(
            reference_text,
            language,
            &concat_ctc,
            total_enc_frames,
            if concat_wb.is_empty() {
                None
            } else {
                Some(&concat_wb)
            },
            total_mel_frames,
            0.0,
        )?;
        let align_ms = ta.elapsed().as_secs_f64() * 1000.0;
        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;

        Ok(AlignResult {
            text: reference_text.trim().to_owned(),
            words,
            unaligned_words: Vec::new(),
            alignment_warning: warn,
            metrics: TranscribeMetrics {
                audio_duration_s,
                num_chunks: chunks.len(),
                frontend_ms,
                encoder_ms,
                decoder_ms: 0.0,
                align_ms,
                total_ms,
                output_tokens: 0,
                decode_tokens_per_sec: 0.0,
                realtime_factor: if total_ms > 0.0 {
                    audio_duration_s / (total_ms / 1000.0)
                } else {
                    0.0
                },
                precision: self.precision().as_str().to_owned(),
            },
        })
    }

    fn decode_tokens(&self, ids: &[u32]) -> Result<String, EngineError> {
        let text = self
            .tokenizer
            .decode(ids, true)
            .map_err(|e| EngineError::Tokenizer(format!("decode failed: {e}")))?;
        Ok(text.trim().to_owned())
    }

    #[allow(clippy::too_many_arguments)]
    fn align_chunk_text(
        &self,
        text: &str,
        language: Language,
        ctc_logits: &[f32],
        num_enc_frames: usize,
        boundary_logits: Option<&[f32]>,
        valid_mel_frames: usize,
        chunk_offset_s: f64,
    ) -> Result<(Vec<WordTimestamp>, Option<String>), EngineError> {
        let no_space =
            language.is_no_space() || (language == Language::Auto && is_cjk_or_kana_script(text));
        let words_with_labels = self.map_to_ctc_labels(text, no_space)?;
        let blank_id = self.align_tokenizer.token_to_id("▁").ok_or_else(|| {
            EngineError::Tokenizer("missing '▁' blank token in alignment_tokenizer".to_owned())
        })? as usize;
        let ctc_vocab = self.model.config().alignment_head_config.vocab_size;
        Ok(align_words_single_chunk(
            &words_with_labels,
            ctc_logits,
            num_enc_frames,
            ctc_vocab,
            blank_id,
            boundary_logits,
            valid_mel_frames,
            chunk_offset_s,
            self.align_params,
        ))
    }

    /// Splits `text` into words/tokens matching `CohereAsrV2Processor._split_words` and encodes
    /// each with `alignment_tokenizer` after NFKC + casefold.
    fn map_to_ctc_labels(
        &self,
        text: &str,
        no_space: bool,
    ) -> Result<Vec<(String, Vec<usize>)>, EngineError> {
        let blank_id = self.align_tokenizer.token_to_id("▁").unwrap_or(u32::MAX);
        let words: Vec<String> = if no_space {
            let enc = self
                .tokenizer
                .encode(text, false)
                .map_err(|e| EngineError::Tokenizer(format!("encode failed: {e}")))?;
            reassemble_sp_tokens(enc.get_tokens())
        } else {
            text.split_whitespace().map(str::to_owned).collect()
        };

        let mut out = Vec::with_capacity(words.len());
        for word in words {
            let norm = normalize_for_alignment(&word);
            let enc = self
                .align_tokenizer
                .encode(norm, false)
                .map_err(|e| EngineError::Tokenizer(format!("alignment encode failed: {e}")))?;
            let labels: Vec<usize> = enc
                .get_ids()
                .iter()
                .copied()
                .filter(|&id| id != blank_id)
                .map(|id| id as usize)
                .collect();
            out.push((word, labels));
        }
        Ok(out)
    }
}

fn parse_sp_byte_token(tok: &str) -> Option<u8> {
    let hex = tok.strip_prefix("<0x")?.strip_suffix('>')?;
    if hex.len() == 2 {
        u8::from_str_radix(hex, 16).ok()
    } else {
        None
    }
}

/// Reassembles SentencePiece `<0xNN>` UTF-8 byte-fallback tokens back into whole Unicode characters
/// (preventing raw `<0xE7>` strings from being encoded as ASCII by the alignment tokenizer).
fn reassemble_sp_tokens(tokens: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(tokens.len());
    let mut byte_buf: Vec<u8> = Vec::new();
    let flush_bytes = |buf: &mut Vec<u8>, out: &mut Vec<String>| {
        if !buf.is_empty() {
            if let Ok(s) = std::str::from_utf8(buf) {
                for ch in s.chars() {
                    if !ch.is_whitespace() {
                        out.push(ch.to_string());
                    }
                }
            }
            buf.clear();
        }
    };
    for tok in tokens {
        if let Some(b) = parse_sp_byte_token(tok) {
            byte_buf.push(b);
            if let Ok(s) = std::str::from_utf8(&byte_buf) {
                for ch in s.chars() {
                    if !ch.is_whitespace() {
                        out.push(ch.to_string());
                    }
                }
                byte_buf.clear();
            }
        } else {
            flush_bytes(&mut byte_buf, &mut out);
            let cleaned = tok.replace('▁', " ").trim().to_owned();
            if !cleaned.is_empty() {
                out.push(cleaned);
            }
        }
    }
    flush_bytes(&mut byte_buf, &mut out);
    out
}

fn join_chunk_texts(parts: &[String], language: Language) -> String {
    if parts.is_empty() {
        return String::new();
    }
    let joined_no_space: String = parts.iter().map(|s| s.trim()).collect();
    let no_space = language.is_no_space()
        || (language == Language::Auto && is_cjk_or_kana_script(&joined_no_space));
    if no_space {
        joined_no_space
    } else {
        parts
            .iter()
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join(" ")
    }
}

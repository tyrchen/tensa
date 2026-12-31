use tensa_qwen4_backend::SampleParams;

use crate::core::{FinishReason, SamplingParams};

/// Default zero-copy draft shortlist vocabulary (`151,680` covers 99.9%+ of EN, Code, CJK, and
/// chat tokens in Qwen4's 248,320 vocabulary, cutting 3-bit `draft_lm_head` bandwidth by 39%!).
pub const DRAFT_SHORTLIST_VOCAB: u32 = 151_680;

/// Counts the draft tokens a verify pass confirms (sample-and-match, `clade:RFC-136`).
///
/// `verify_ids` is the verify input `[last_committed, d_1, .., d_k]` and `targets[j]` is the token
/// the main model itself picked (argmax, or a sample from its own filtered distribution) after
/// position `j`. Draft `d_{j+1}` is kept only while it equals `targets[j]`; the first mismatch ends
/// the cycle and `targets[accepted]` is emitted in its place. Every emitted token is therefore the
/// main model's own draw given a prefix it also drew, so the output distribution equals plain
/// token-by-token decoding for any draft source and any sampler setting.
#[must_use]
pub(crate) fn matched_draft_len(verify_ids: &[i32], targets: &[u32]) -> usize {
    verify_ids
        .iter()
        .skip(1)
        .zip(targets)
        .take_while(|&(&drafted, &target)| u32::try_from(drafted).is_ok_and(|d| d == target))
        .count()
}

/// GPU sampling configuration for decode & Lightning MTP speculative decoding.
#[derive(Debug, Clone, Copy)]
pub struct SamplingConfig {
    /// Sampling temperature (`0.0` = deterministic greedy argmax).
    pub temperature: f32,
    /// Top-P nucleus probability threshold (`1.0` = disabled).
    pub top_p: f32,
    /// Top-K candidate cap (`0` = disabled).
    pub top_k: u32,
    /// Min-P relative probability floor (`0.0` = disabled).
    pub min_p: f32,
    /// Repetition penalty (`1.0` = disabled).
    pub repetition_penalty: f32,
    /// OpenAI-style presence penalty (`0.0` = disabled).
    pub presence_penalty: f32,
    /// OpenAI-style frequency penalty (`0.0` = disabled).
    pub frequency_penalty: f32,
    /// Deterministic RNG seed for reproducible stochastic decoding.
    pub seed: u64,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: 42,
        }
    }
}

impl SamplingConfig {
    /// Converts validated HTTP/CLI [`SamplingParams`] into GPU [`SamplingConfig`].
    #[must_use]
    pub fn from_sampling_params(params: &SamplingParams) -> Self {
        let seed = params.seed.unwrap_or_else(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(42, |d| d.as_nanos() as u64)
        });
        Self {
            temperature: params.temperature,
            top_p: params.top_p,
            top_k: u32::try_from(params.top_k).unwrap_or(0),
            min_p: params.min_p,
            repetition_penalty: params.repetition_penalty,
            presence_penalty: params.presence_penalty,
            frequency_penalty: params.frequency_penalty,
            seed,
        }
    }

    /// Returns `true` when sampling is strictly greedy (`temperature <= 0.0`).
    #[must_use]
    pub fn is_greedy(&self) -> bool {
        self.temperature <= 0.0
    }

    /// Returns `true` if any history penalty is active.
    #[must_use]
    pub fn has_penalties(&self) -> bool {
        (self.repetition_penalty - 1.0).abs() > 1e-6
            || self.presence_penalty.abs() > 1e-6
            || self.frequency_penalty.abs() > 1e-6
    }

    /// Converts to GPU [`SampleParams`] for `s` rows over vocabulary `vocab` at `step_seed`.
    #[must_use]
    pub fn to_gpu_params(
        &self,
        s: u32,
        vocab: u32,
        src_is_f32: bool,
        step_seed: u32,
    ) -> SampleParams {
        self.to_gpu_params_full(s, vocab, vocab, src_is_f32, step_seed)
    }

    /// Converts to GPU [`SampleParams`] with explicit `full_vocab` for compacted vocabulary
    /// remapping (`clade:DES-399`).
    #[must_use]
    pub fn to_gpu_params_full(
        &self,
        s: u32,
        active_vocab: u32,
        full_vocab: u32,
        src_is_f32: bool,
        step_seed: u32,
    ) -> SampleParams {
        SampleParams {
            s,
            v: active_vocab,
            src_is_f32: u32::from(src_is_f32),
            top_k: self.top_k,
            inv_temp: if self.temperature > 0.0 {
                1.0 / self.temperature
            } else {
                0.0
            },
            top_p: self.top_p.clamp(1e-4, 1.0),
            min_p: self.min_p.clamp(0.0, 0.9999),
            rng_seed: step_seed,
            use_vocab_map: 0,
            full_vocab,
        }
    }
}

/// Performance & acceptance telemetry for one Lightning MTP generation run.
#[derive(Debug, Clone)]
pub struct MtpReport {
    /// Emitted output token IDs.
    pub token_ids: Vec<u32>,
    /// Prompt token count.
    pub prompt_tokens: usize,
    /// Time to first token in seconds.
    pub ttft_secs: f64,
    /// Steady-state decode duration in seconds (excluding first token).
    pub decode_secs: f64,
    /// Total speculative draft tokens proposed.
    pub total_drafted: usize,
    /// Total speculative draft tokens accepted by the 40-layer main model.
    pub total_accepted: usize,
    /// Total speculative verify cycles executed.
    pub verify_cycles: usize,
    /// Cycles satisfied at zero GPU draft cost by the 6-gram Prompt Lookup drafter.
    pub prompt_lookup_cycles: usize,
    /// Mean host CPU encoding latency per verify cycle in microseconds.
    pub mean_encode_us: f64,
}

impl MtpReport {
    /// Steady-state decode throughput in tokens/sec.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn decode_tok_per_sec(&self) -> f64 {
        let n = self.token_ids.len().saturating_sub(1);
        if n == 0 || self.decode_secs <= 0.0 {
            0.0
        } else {
            (n as f64) / self.decode_secs
        }
    }

    /// Mean tokens committed per verify cycle (`1.0 + accepted / cycles`).
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn mean_tokens_per_cycle(&self) -> f64 {
        if self.verify_cycles == 0 {
            1.0
        } else {
            1.0 + (self.total_accepted as f64) / (self.verify_cycles as f64)
        }
    }

    /// Draft acceptance rate in `[0.0, 1.0]`.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn acceptance_rate(&self) -> f64 {
        if self.total_drafted == 0 {
            0.0
        } else {
            (self.total_accepted as f64) / (self.total_drafted as f64)
        }
    }
}

/// Telemetry returned by [`crate::engine::Qwen4Model::generate_server_stream`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct StreamGenerationStats {
    /// Total prompt tokens (including cached prefix).
    pub prompt_tokens: usize,
    /// Prompt tokens skipped via `/v1/state/fork` or automatic prefix cache reuse.
    pub cached_prefix_tokens: usize,
    /// Number of newly generated tokens emitted.
    pub generated_tokens: usize,
    /// Generated token IDs emitted to the caller.
    pub generated_ids: Vec<u32>,
    /// Exact generated token IDs actually fed into `ModelCache` (invariant:
    /// `prompt_tokens + cached_generated_ids.len() == cache.processed_tokens as usize`).
    pub cached_generated_ids: Vec<u32>,
    /// Time to first token in seconds.
    pub ttft_secs: f64,
    /// Decode duration after the first token in seconds.
    pub decode_secs: f64,
    /// Terminal stop reason.
    pub finish_reason: FinishReason,
    /// Whether embedded Lightning MTP speculative decoding ran.
    pub mtp_used: bool,
    /// Total draft tokens proposed by MTP.
    pub mtp_total_drafts: usize,
    /// Total draft tokens accepted by the 40-layer main model.
    pub mtp_accepted_drafts: usize,
    /// Number of MTP verify passes executed.
    pub mtp_verify_steps: usize,
}

impl Default for StreamGenerationStats {
    fn default() -> Self {
        Self {
            prompt_tokens: 0,
            cached_prefix_tokens: 0,
            generated_tokens: 0,
            generated_ids: Vec::new(),
            cached_generated_ids: Vec::new(),
            ttft_secs: 0.0,
            decode_secs: 0.0,
            finish_reason: FinishReason::Stop,
            mtp_used: false,
            mtp_total_drafts: 0,
            mtp_accepted_drafts: 0,
            mtp_verify_steps: 0,
        }
    }
}

impl StreamGenerationStats {
    /// Constructs telemetry for a request cancelled before prefill started.
    #[must_use]
    pub fn cancelled(prompt_tokens: usize) -> Self {
        Self {
            prompt_tokens,
            finish_reason: FinishReason::Cancelled,
            ..Self::default()
        }
    }

    /// Steady-state decode throughput in tokens/sec (excluding first token prefill).
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn decode_tok_per_sec(&self) -> f64 {
        let n = self.generated_tokens.saturating_sub(1);
        if n == 0 || self.decode_secs <= 0.0 {
            0.0
        } else {
            (n as f64) / self.decode_secs
        }
    }

    /// Fraction of drafted tokens accepted (`0.0..=1.0`).
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn mtp_acceptance_rate(&self) -> f64 {
        if self.mtp_total_drafts == 0 {
            0.0
        } else {
            (self.mtp_accepted_drafts as f64) / (self.mtp_total_drafts as f64)
        }
    }
}

/// Minimum n-gram length for zero-cost Prompt Lookup drafting (`clade:DES-476` P5: strict 4-gram
/// prevents 3-gram false positives on prose/JSON while preserving exact code/edit continuations).
pub const PROMPT_LOOKUP_MIN_NGRAM: usize = 4;

/// Maximum n-gram length tried first by [`PromptLookupDrafter`].
pub const PROMPT_LOOKUP_MAX_NGRAM: usize = 6;

/// Zero-cost 6-gram..4-gram Prompt Lookup hybrid drafter (for refactoring, editing, and structured
/// repetition where exact suffix matches give 0.00 ms drafting!). Its drafts carry no probability,
/// which sample-and-match verification does not need, so it serves greedy and sampled decoding.
#[derive(Debug, Default)]
pub struct PromptLookupDrafter {
    history: Vec<u32>,
}

impl PromptLookupDrafter {
    /// Seeds history with the prompt tokens.
    #[must_use]
    pub fn new(prompt_ids: &[u32]) -> Self {
        Self {
            history: prompt_ids.to_vec(),
        }
    }

    /// Appends newly committed tokens.
    pub fn extend(&mut self, toks: &[u32]) {
        self.history.extend_from_slice(toks);
    }

    /// Attempts to propose `k` continuation tokens by finding the most recent exact suffix match
    /// of length `6` down to strict `4` (`PROMPT_LOOKUP_MIN_NGRAM`) inside `history`.
    #[must_use]
    pub fn try_draft(&self, k: usize) -> Option<Vec<u32>> {
        let n = self.history.len();
        if k == 0 || n < PROMPT_LOOKUP_MIN_NGRAM + k + 1 {
            return None;
        }
        for ngram in (PROMPT_LOOKUP_MIN_NGRAM..=PROMPT_LOOKUP_MAX_NGRAM).rev() {
            if n < ngram + k + 1 {
                continue;
            }
            let needle = &self.history[n - ngram..n];
            let search_end = n - ngram - k;
            // Scan backwards from the most recent occurrence for freshest code/variable matches.
            let mut i = search_end;
            loop {
                if &self.history[i..i + ngram] == needle {
                    return Some(self.history[i + ngram..i + ngram + k].to_vec());
                }
                if i == 0 {
                    break;
                }
                i -= 1;
            }
        }
        None
    }
}

/// Zero-GPU-overhead sliding-window detector for degenerate token repetition loops (e.g. an
/// agent trapped emitting the same phrase or tool call verbatim until `max_tokens`).
///
/// Thresholds are deliberately conservative so legitimate repetitive code, markdown tables, or
/// JSON arrays never false-positive, while runaway loops halt cleanly within ~64–128 tokens
/// without disabling Lightning MTP speculative decoding.
#[derive(Debug, Default)]
pub struct DegenerateLoopDetector {
    recent: Vec<u32>,
}

impl DegenerateLoopDetector {
    const WINDOW_KEEP: usize = 512;
    const WINDOW_TRIM_AT: usize = 768;
    const MAX_PERIOD: usize = 64;

    /// Creates an empty detector.
    #[must_use]
    pub fn new() -> Self {
        Self {
            recent: Vec::with_capacity(256),
        }
    }

    /// Appends `tok` and returns `Some(period)` if the tail exhibits a degenerate repeating cycle.
    pub fn push(&mut self, tok: u32) -> Option<usize> {
        self.recent.push(tok);
        if self.recent.len() > Self::WINDOW_TRIM_AT {
            let drain_n = self.recent.len() - Self::WINDOW_KEEP;
            self.recent.drain(..drain_n);
        }
        let n = self.recent.len();
        let max_p = Self::MAX_PERIOD.min(n / 6);
        for p in 1..=max_p {
            // Fast reject on the very last element before checking full blocks.
            if self.recent[n - 1] != self.recent[n - 1 - p] {
                continue;
            }
            let (min_reps, min_total) = match p {
                1 => (64, 64),
                2..=8 => (16, 64),
                _ => (6, 128),
            };
            let need_len = (p * min_reps).max(min_total);
            if n < need_len {
                continue;
            }
            let pattern = &self.recent[n - p..n];
            let mut matched_len = p;
            while matched_len + p <= n
                && &self.recent[n - matched_len - p..n - matched_len] == pattern
            {
                matched_len += p;
                if matched_len >= need_len {
                    return Some(p);
                }
            }
        }
        None
    }
}

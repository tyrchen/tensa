//! 400 ms full-duplex wire protocol state machine, `<delegation>` async task parser, and
//! `SpeechPolicy` repetition-penalty target masking (`clade:RFC-175`, `clade:DES-598`).
#![forbid(unsafe_code)]

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::{
    config::{DuplexProtocolConfig, DuplexSpecialIds},
    error::{Llada3Error, Result},
};

/// Maximum tokens emitted by the Thinker in a single 400 ms duplex chunk:
/// 1 state token + up to 5 content tokens + optional `<turn_eos>` + `<|im_end|>`.
pub const MAX_DUPLEX_CHUNK_TOKENS: usize = 8;

/// Conversation state emitted at position 0 of every 400 ms duplex chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DuplexState {
    /// Assistant remains silent (`<silence>`).
    Silence,
    /// Assistant emits spoken reply text (`<response>`).
    Response,
    /// Assistant emits a brief acknowledgment (`<backchannel>`).
    Backchannel,
    /// User interrupted; stop speaking and flush unplayed Talker frames (`<listen>`).
    Listen,
}

/// Parsed outcome of a single 400 ms Thinker duplex step.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParsedDuplexChunk {
    /// Decision state for this 400 ms tick.
    pub state: DuplexState,
    /// Spoken text token IDs intended for the Talker (excluding control tokens and delegation
    /// payloads).
    pub text_token_ids: Vec<u32>,
    /// Decoded spoken text fragment (empty when silent/listening/inside delegation).
    pub spoken_text: String,
    /// Completed `<delegation>...</delegation>` task payloads finalized on this tick.
    pub delegations: Vec<String>,
    /// Whether `<turn_eos>` was emitted in this chunk.
    pub turn_eos: bool,
    /// Protocol anomaly diagnostics (empty on a clean step).
    pub protocol_errors: Vec<String>,
}

/// Streaming `<delegation>...</delegation>` extractor across 400 ms chunks.
#[derive(Debug, Clone, Default)]
pub struct DelegationParser {
    in_tag: bool,
    pending_text: String,
    payload: String,
}

impl DelegationParser {
    /// Maximum buffered delegation payload length (64 KiB) to guard against unclosed tags.
    const MAX_PAYLOAD_BYTES: usize = 64 * 1024;

    /// Resets parser state (e.g. on turn end or barge-in).
    pub fn reset(&mut self) {
        self.in_tag = false;
        self.pending_text.clear();
        self.payload.clear();
    }

    /// Returns `true` when currently inside an unclosed `<delegation>` tag.
    #[must_use]
    pub const fn is_active(&self) -> bool {
        self.in_tag
    }

    /// Feeds newly decoded text from a single chunk and returns `(audible_speech,
    /// completed_delegations)`.
    pub fn push(&mut self, fragment: &str) -> (String, Vec<String>) {
        self.pending_text.push_str(fragment);
        let mut audible = String::new();
        let mut completed = Vec::new();

        loop {
            if !self.in_tag {
                if let Some(idx) = self.pending_text.find("<delegation>") {
                    audible.push_str(&self.pending_text[..idx]);
                    self.pending_text.drain(..idx + "<delegation>".len());
                    self.in_tag = true;
                    self.payload.clear();
                } else {
                    // Hold back a potential partial prefix of "<delegation>"
                    let keep = partial_suffix_len(&self.pending_text, "<delegation>");
                    let emit_len = self.pending_text.len() - keep;
                    audible.push_str(&self.pending_text[..emit_len]);
                    self.pending_text.drain(..emit_len);
                    break;
                }
            } else if let Some(idx) = self.pending_text.find("</delegation>") {
                self.payload.push_str(&self.pending_text[..idx]);
                self.pending_text.drain(..idx + "</delegation>".len());
                self.in_tag = false;
                let trimmed = self.payload.trim().to_owned();
                if !trimmed.is_empty() {
                    completed.push(trimmed);
                }
                self.payload.clear();
            } else {
                let keep = partial_suffix_len(&self.pending_text, "</delegation>");
                let take_len = self.pending_text.len() - keep;
                if self.payload.len().saturating_add(take_len) <= Self::MAX_PAYLOAD_BYTES {
                    self.payload.push_str(&self.pending_text[..take_len]);
                }
                self.pending_text.drain(..take_len);
                break;
            }
        }

        (audible, completed)
    }
}

fn partial_suffix_len(haystack: &str, needle: &str) -> usize {
    let max_check = haystack.len().min(needle.len().saturating_sub(1));
    for len in (1..=max_check).rev() {
        if haystack.is_char_boundary(haystack.len() - len)
            && needle.is_char_boundary(len)
            && haystack.ends_with(&needle[..len])
        {
            return len;
        }
    }
    0
}

/// Stateful 400 ms duplex protocol encoder/parser matching `chatml_duplex_imend_400ms5_strict_v2`.
#[derive(Debug, Clone)]
pub struct DuplexProtocol {
    ids: DuplexSpecialIds,
    max_text_tokens: usize,
    audio_token_id: u32,
    delegation: DelegationParser,
}

impl DuplexProtocol {
    /// Creates a new protocol handler from `thinker/config.json`.
    #[must_use]
    pub fn new(cfg: &DuplexProtocolConfig, audio_token_id: u32) -> Self {
        Self {
            ids: cfg.ids,
            max_text_tokens: cfg.max_text_tokens,
            audio_token_id,
            delegation: DelegationParser::default(),
        }
    }

    /// Protocol special control token IDs.
    #[must_use]
    pub const fn ids(&self) -> DuplexSpecialIds {
        self.ids
    }

    /// Audio placeholder token ID (`157168`).
    #[must_use]
    pub const fn audio_token_id(&self) -> u32 {
        self.audio_token_id
    }

    /// Maximum spoken text tokens per 400 ms chunk (`5`).
    #[must_use]
    pub const fn max_text_tokens(&self) -> usize {
        self.max_text_tokens
    }

    /// Resets stateful tag tracking across sessions.
    pub fn reset(&mut self) {
        self.delegation.reset();
    }

    /// Builds the 5-token audio placeholder slot sequence for a single 400 ms chunk, returning
    /// `(input_ids, audio_offset)` where `input_ids[audio_offset..audio_offset+5]` will be
    /// replaced with the projected AuT embeddings.
    #[must_use]
    pub fn chunk_placeholder_ids(&self) -> (Vec<u32>, usize) {
        (vec![self.audio_token_id; 5], 0)
    }

    /// Parses raw token IDs emitted by Thinker for one 400 ms tick.
    ///
    /// # Errors
    ///
    /// Returns [`Llada3Error::Protocol`] if the emitted sequence is empty or lacks a valid leading
    /// duplex state token.
    pub fn parse_tokens<F>(&mut self, tokens: &[u32], mut decode_fn: F) -> Result<ParsedDuplexChunk>
    where
        F: FnMut(&[u32]) -> String,
    {
        if tokens.is_empty() {
            return Err(Llada3Error::Protocol(
                "empty token sequence from Thinker duplex step".to_owned(),
            ));
        }

        let state = match tokens[0] {
            id if id == self.ids.silence => DuplexState::Silence,
            id if id == self.ids.response => DuplexState::Response,
            id if id == self.ids.backchannel => DuplexState::Backchannel,
            id if id == self.ids.listen => DuplexState::Listen,
            other => {
                return Err(Llada3Error::Protocol(format!(
                    "unexpected leading duplex state token {other}"
                )));
            }
        };

        let mut protocol_errors = Vec::new();
        let has_im_end = tokens.last().copied() == Some(self.ids.im_end);
        if !has_im_end {
            protocol_errors.push("missing trailing im_end token".to_owned());
        }

        let body_end = if has_im_end {
            tokens.len() - 1
        } else {
            tokens.len()
        };
        let mut turn_eos = false;
        let mut text_ids = Vec::new();
        for &tok in &tokens[1..body_end] {
            if tok == self.ids.turn_eos {
                turn_eos = true;
            } else if tok == self.ids.silence
                || tok == self.ids.response
                || tok == self.ids.backchannel
                || tok == self.ids.listen
                || tok == self.ids.im_end
            {
                protocol_errors.push(format!("unexpected interior control token {tok}"));
            } else {
                text_ids.push(tok);
            }
        }

        if matches!(state, DuplexState::Silence | DuplexState::Listen) && !text_ids.is_empty() {
            protocol_errors.push(format!(
                "state {state:?} emitted {} unexpected text tokens",
                text_ids.len()
            ));
        }
        if text_ids.len() > self.max_text_tokens {
            protocol_errors.push(format!(
                "emitted {} text tokens > max {}",
                text_ids.len(),
                self.max_text_tokens
            ));
        }

        if state == DuplexState::Listen {
            self.delegation.reset();
            return Ok(ParsedDuplexChunk {
                state,
                text_token_ids: Vec::new(),
                spoken_text: String::new(),
                delegations: Vec::new(),
                turn_eos,
                protocol_errors,
            });
        }

        let raw_text = if text_ids.is_empty() {
            String::new()
        } else {
            decode_fn(&text_ids)
        };
        let (spoken_text, delegations) = self.delegation.push(&raw_text);
        if turn_eos {
            self.delegation.reset();
        }

        Ok(ParsedDuplexChunk {
            state,
            text_token_ids: text_ids,
            spoken_text,
            delegations,
            turn_eos,
            protocol_errors,
        })
    }
}

/// Session-local repetition-penalty and control-token policy matching upstream `SpeechPolicy`.
#[derive(Debug, Clone)]
pub struct SpeechPolicy {
    control_ids: HashSet<u32>,
    penalty: f32,
    history_window: usize,
    history: Vec<u32>,
}

impl SpeechPolicy {
    /// Creates a validated speech sampling policy (`penalty in [1.0, 2.0]`, `window in 1..=1024`).
    ///
    /// # Errors
    ///
    /// Returns [`Llada3Error::InvalidArg`] if parameters are out of range.
    pub fn new(ids: DuplexSpecialIds, penalty: f32, history_window: usize) -> Result<Self> {
        if !(1.0..=2.0).contains(&penalty) || !penalty.is_finite() {
            return Err(Llada3Error::invalid_arg(
                "repetition_penalty",
                "must be finite and in [1.0, 2.0]",
            ));
        }
        if history_window == 0 || history_window > 1024 {
            return Err(Llada3Error::invalid_arg(
                "history_window",
                "must be in 1..=1024",
            ));
        }
        let mut control_ids = HashSet::with_capacity(8);
        control_ids.insert(ids.silence);
        control_ids.insert(ids.response);
        control_ids.insert(ids.backchannel);
        control_ids.insert(ids.listen);
        control_ids.insert(ids.turn_eos);
        control_ids.insert(ids.im_end);
        Ok(Self {
            control_ids,
            penalty,
            history_window,
            history: Vec::with_capacity(history_window),
        })
    }

    /// Applies repetition penalty to non-control recent history tokens in-place on `logits`.
    pub fn apply_to_logits(&self, logits: &mut [f32]) {
        if (self.penalty - 1.0).abs() < f32::EPSILON || self.history.is_empty() {
            return;
        }
        let mut seen = HashSet::with_capacity(self.history.len());
        for &tok in &self.history {
            if !self.control_ids.contains(&tok)
                && seen.insert(tok)
                && let Some(slot) = logits.get_mut(tok as usize)
            {
                if *slot < 0.0 {
                    *slot *= self.penalty;
                } else {
                    *slot /= self.penalty;
                }
            }
        }
    }

    /// Updates sliding speech token history after a parsed chunk.
    pub fn observe_chunk(&mut self, chunk: &ParsedDuplexChunk) {
        if chunk.turn_eos || chunk.state == DuplexState::Listen || !chunk.protocol_errors.is_empty()
        {
            self.history.clear();
        } else if matches!(
            chunk.state,
            DuplexState::Response | DuplexState::Backchannel
        ) {
            for &id in &chunk.text_token_ids {
                if !self.control_ids.contains(&id) {
                    self.history.push(id);
                }
            }
            if self.history.len() > self.history_window {
                let drop_n = self.history.len() - self.history_window;
                self.history.drain(..drop_n);
            }
        }
    }
}

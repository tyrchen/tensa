//! Streaming post-processing decode chain for Fish Audio Realtime1-Mini-ATD (`clade:RFC-134`).
//!
//! Exact Rust implementation of `fishaudio/realtime1-mini-atd/decode_chain.py`:
//! 1. [`TwoChunkAggregator`]: two-chunk event probability summation with cooldown and voice re-arm.
//! 2. [`TurnStateMachine`]: turn-state grammar enforcement with confirmation window and silence
//!    timeout.
//! 3. [`SessionResetPolicy`]: quiet-boundary soft reset (`906` chunks) and hard limit (`2000`
//!    chunks).

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::atd::{
    config::DecodeDefaults,
    error::{FishAtdError, Result},
};

/// Default quiet-boundary soft reset limit in chunks (`906` chunks ≈ 4.83 min).
pub const SOFT_RESET_CHUNKS: usize = 906;
/// Default hard context reset limit in chunks (`2000` chunks ≈ 10.67 min).
pub const HARD_RESET_CHUNKS: usize = 2000;
/// Consecutive quiet chunks required before firing a soft reset.
pub const RESET_QUIET_CHUNKS: usize = 6;

/// Ordered 8-class turn-detection token vocabulary (`TURN_TOKEN_ORDER`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[repr(usize)]
pub enum TurnToken {
    /// `<|background_user_silent|>`
    BgSilent = 0,
    /// `<|background_user_speak|>`
    BgSpeak = 1,
    /// `<|background_third_party|>`
    BgThirdParty = 2,
    /// `<|user_turn_taken|>`
    EvTaken = 3,
    /// `<|user_backchannel|>`
    EvBackchannel = 4,
    /// `<|user_turn_end_eager|>`
    EvEager = 5,
    /// `<|user_turn_resumed|>`
    EvResumed = 6,
    /// `<|user_turn_end|>`
    EvTurnEnd = 7,
}

/// Canonical 8-token order matching `config.json`'s `turn_token_ids`.
pub const ALL_TURN_TOKENS: [TurnToken; 8] = [
    TurnToken::BgSilent,
    TurnToken::BgSpeak,
    TurnToken::BgThirdParty,
    TurnToken::EvTaken,
    TurnToken::EvBackchannel,
    TurnToken::EvEager,
    TurnToken::EvResumed,
    TurnToken::EvTurnEnd,
];

/// Canonical 5 event tokens in exact reference tie-break order.
pub const EVENT_TOKENS: [TurnToken; 5] = [
    TurnToken::EvTaken,
    TurnToken::EvBackchannel,
    TurnToken::EvEager,
    TurnToken::EvResumed,
    TurnToken::EvTurnEnd,
];

impl TurnToken {
    /// Returns the exact canonical special-token string used in the reference implementation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BgSilent => "<|background_user_silent|>",
            Self::BgSpeak => "<|background_user_speak|>",
            Self::BgThirdParty => "<|background_third_party|>",
            Self::EvTaken => "<|user_turn_taken|>",
            Self::EvBackchannel => "<|user_backchannel|>",
            Self::EvEager => "<|user_turn_end_eager|>",
            Self::EvResumed => "<|user_turn_resumed|>",
            Self::EvTurnEnd => "<|user_turn_end|>",
        }
    }

    /// Converts a 0..8 class index to a [`TurnToken`].
    #[must_use]
    pub const fn from_index(idx: usize) -> Option<Self> {
        if idx < ALL_TURN_TOKENS.len() {
            Some(ALL_TURN_TOKENS[idx])
        } else {
            None
        }
    }

    /// Class index in `0..8`.
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Event slot index in `0..5`, or `None` for background tokens.
    #[must_use]
    pub const fn event_index(self) -> Option<usize> {
        match self {
            Self::EvTaken => Some(0),
            Self::EvBackchannel => Some(1),
            Self::EvEager => Some(2),
            Self::EvResumed => Some(3),
            Self::EvTurnEnd => Some(4),
            Self::BgSilent | Self::BgSpeak | Self::BgThirdParty => None,
        }
    }

    /// Returns `true` for the three background state tokens.
    #[must_use]
    pub const fn is_background(self) -> bool {
        matches!(self, Self::BgSilent | Self::BgSpeak | Self::BgThirdParty)
    }

    /// Returns `true` for the five transition event tokens.
    #[must_use]
    pub const fn is_event(self) -> bool {
        !self.is_background()
    }

    /// Returns `true` for tokens indicating active caller voice (`VOICE_TOKENS`).
    #[must_use]
    pub const fn is_voice(self) -> bool {
        matches!(
            self,
            Self::BgSpeak | Self::EvTaken | Self::EvResumed | Self::EvBackchannel
        )
    }

    /// Fallback background class when a raw event token is suppressed (`CLASS_BACKGROUND`).
    #[must_use]
    pub const fn class_background(self) -> Self {
        match self {
            Self::EvTurnEnd | Self::EvEager => Self::BgSilent,
            Self::EvTaken | Self::EvResumed | Self::EvBackchannel => Self::BgSpeak,
            bg => bg,
        }
    }
}

impl fmt::Display for TurnToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Parameters controlling [`TwoChunkAggregator`].
#[derive(Debug, Clone, PartialEq)]
pub struct AggregatorParams {
    /// Two-chunk probability sum threshold (`0.6`).
    pub theta: f32,
    /// Cooldown extension single-chunk probability threshold (`0.2`).
    pub theta_ev: f32,
    /// Cooldown window radius in chunks (`2`).
    pub tol: usize,
    /// Per-event voice re-arm mask (indexed by `TurnToken::event_index()`; default only
    /// `EvEager`).
    pub voice_rearm: [bool; 5],
}

impl Default for AggregatorParams {
    fn default() -> Self {
        let mut voice_rearm = [false; 5];
        voice_rearm[2] = true; // EvEager
        Self {
            theta: 0.6,
            theta_ev: 0.2,
            tol: 2,
            voice_rearm,
        }
    }
}

impl AggregatorParams {
    /// Builds validated parameters from [`DecodeDefaults`].
    ///
    /// # Errors
    ///
    /// Returns [`FishAtdError::InvalidArg`] if thresholds are out of range.
    pub fn from_defaults(d: &DecodeDefaults) -> Result<Self> {
        let params = Self {
            theta: d.theta,
            theta_ev: d.theta_ev,
            tol: d.tol,
            ..Self::default()
        };
        params.validate()?;
        Ok(params)
    }

    /// Validates parameter ranges.
    ///
    /// # Errors
    ///
    /// Returns [`FishAtdError::InvalidArg`] if any threshold is out of bounds.
    pub fn validate(&self) -> Result<()> {
        if !(self.theta > 0.0 && self.theta <= 2.0) {
            return Err(FishAtdError::InvalidArg {
                field: "theta",
                reason: format!("expected (0, 2], got {}", self.theta),
            });
        }
        if !(self.theta_ev > 0.0 && self.theta_ev <= 1.0) {
            return Err(FishAtdError::InvalidArg {
                field: "theta_ev",
                reason: format!("expected (0, 1], got {}", self.theta_ev),
            });
        }
        Ok(())
    }
}

/// Two-chunk event probability aggregator with cooldown window and voice re-arming.
#[derive(Debug, Clone)]
pub struct TwoChunkAggregator {
    params: AggregatorParams,
    k: usize,
    prev: Option<[f32; 8]>,
    anchor: [Option<usize>; 5],
    last_ref: [Option<usize>; 5],
    voice_since: [bool; 5],
}

impl TwoChunkAggregator {
    /// Creates a new aggregator with validated parameters.
    ///
    /// # Errors
    ///
    /// Propagates [`AggregatorParams::validate`].
    pub fn new(params: AggregatorParams) -> Result<Self> {
        params.validate()?;
        Ok(Self {
            params,
            k: 0,
            prev: None,
            anchor: [None; 5],
            last_ref: [None; 5],
            voice_since: [false; 5],
        })
    }

    /// Resets aggregator state for a fresh turn/session.
    pub fn reset(&mut self) {
        self.k = 0;
        self.prev = None;
        self.anchor = [None; 5];
        self.last_ref = [None; 5];
        self.voice_since = [false; 5];
    }

    fn is_open(&self, ev_idx: usize, k: usize) -> bool {
        let Some(_) = self.anchor[ev_idx] else {
            return false;
        };
        let Some(ref_k) = self.last_ref[ev_idx] else {
            return false;
        };
        k.saturating_sub(ref_k) <= self.params.tol
            && !(self.params.voice_rearm[ev_idx] && self.voice_since[ev_idx])
    }

    /// Consumes the raw argmax token and 8-way softmax probabilities, returning
    /// `(aggregated_token, optional_rule_name)`.
    pub fn step(
        &mut self,
        raw_token: TurnToken,
        probs: [f32; 8],
    ) -> (TurnToken, Option<&'static str>) {
        let k = self.k;
        let mut out = raw_token.class_background();
        let mut best: Option<(f32, f32, TurnToken)> = None;

        for (ev_idx, &ev) in EVENT_TOKENS.iter().enumerate() {
            let pk = probs[ev.index()];
            let prev_p = self.prev.map_or(0.0, |p| p[ev.index()]);
            let score = pk + prev_p;
            let open = self.is_open(ev_idx, k);
            if score >= self.params.theta && !open {
                let replace = match best {
                    None => true,
                    Some((b_score, b_pk, b_ev)) => {
                        score > b_score
                            || (score == b_score && pk > b_pk)
                            || (score == b_score && pk == b_pk && ev.as_str() > b_ev.as_str())
                    }
                };
                if replace {
                    best = Some((score, pk, ev));
                }
            } else if open && pk >= self.params.theta_ev {
                self.last_ref[ev_idx] = Some(k);
            }
        }

        if let Some((_, _, chosen)) = best {
            out = chosen;
            if let Some(ci) = chosen.event_index() {
                self.anchor[ci] = Some(k);
                self.last_ref[ci] = Some(k);
                self.voice_since[ci] = false;
            }
        }

        if out.is_voice() {
            for ev_idx in 0..EVENT_TOKENS.len() {
                if let Some(a) = self.anchor[ev_idx]
                    && k > a
                {
                    self.voice_since[ev_idx] = true;
                }
            }
        }

        self.prev = Some(probs);
        self.k += 1;

        if out == raw_token {
            (out, None)
        } else if out.is_event() {
            (out, Some("aggregator_fired"))
        } else {
            (out, Some("aggregator_suppressed"))
        }
    }
}

/// Streaming turn-state grammar enforcer with confirmation window and silence timeout.
#[derive(Debug, Clone)]
pub struct TurnStateMachine {
    k_confirm: usize,
    max_silent_chunks: usize,
    confirm_extra_chunks: usize,
    turn: bool,
    pending: bool,
    n_no_onset: usize,
    n_since_eager: usize,
    voice_since_commit: bool,
}

impl TurnStateMachine {
    /// Creates a new turn state machine with the given confirmation and timeout windows.
    #[must_use]
    pub const fn new(
        k_confirm: usize,
        max_silent_chunks: usize,
        confirm_extra_chunks: usize,
    ) -> Self {
        Self {
            k_confirm,
            max_silent_chunks,
            confirm_extra_chunks,
            turn: false,
            pending: false,
            n_no_onset: 0,
            n_since_eager: 0,
            voice_since_commit: false,
        }
    }

    /// Resets the state machine to idle (no active caller turn).
    pub const fn reset(&mut self) {
        self.turn = false;
        self.pending = false;
        self.n_no_onset = 0;
        self.n_since_eager = 0;
        self.voice_since_commit = false;
    }

    /// Returns `true` when the caller currently holds the floor.
    #[must_use]
    pub const fn in_turn(&self) -> bool {
        self.turn
    }

    /// Returns `true` when an eager end-of-turn is awaiting confirmation or resumption.
    #[must_use]
    pub const fn is_pending_eager(&self) -> bool {
        self.pending
    }

    /// Consecutive non-voice chunks inside the current turn.
    #[must_use]
    pub const fn n_no_onset(&self) -> usize {
        self.n_no_onset
    }

    const fn commit(&mut self) {
        self.turn = false;
        self.pending = false;
        self.n_no_onset = 0;
        self.n_since_eager = 0;
        self.voice_since_commit = false;
    }

    const fn arm(&mut self) {
        self.pending = true;
        self.n_since_eager = 0;
    }

    /// Consumes one aggregated token and returns `(decoded_token, optional_rule_name)`.
    pub fn step(&mut self, token: TurnToken) -> (TurnToken, Option<&'static str>) {
        let voice = token.is_voice();
        if voice {
            self.voice_since_commit = true;
        }

        if !self.turn {
            match token {
                TurnToken::EvTaken => {
                    self.turn = true;
                    self.n_no_onset = 0;
                    return (token, None);
                }
                TurnToken::EvEager | TurnToken::EvTurnEnd if !self.voice_since_commit => {
                    let rule = if token == TurnToken::EvEager {
                        "orphan_eager_dropped"
                    } else {
                        "orphan_turn_end_dropped"
                    };
                    return (TurnToken::BgSilent, Some(rule));
                }
                TurnToken::EvResumed => {
                    self.turn = true;
                    self.n_no_onset = 0;
                    return (TurnToken::BgSpeak, Some("resumed_on_no_turn_as_speak"));
                }
                TurnToken::EvEager => {
                    self.turn = true;
                    self.arm();
                    return (token, None);
                }
                TurnToken::EvTurnEnd => {
                    self.turn = true;
                    self.commit();
                    return (token, None);
                }
                _ => return (token, None),
            }
        }

        if self.pending {
            if voice {
                self.n_no_onset = 0;
                self.pending = false;
                if token == TurnToken::EvResumed {
                    return (TurnToken::EvResumed, None);
                }
                return (TurnToken::EvResumed, Some("resumed_written"));
            }
            if token == TurnToken::EvTurnEnd {
                self.commit();
                return (token, None);
            }
            self.n_since_eager += 1;
            self.n_no_onset += 1;
            if self.n_since_eager >= self.k_confirm + self.confirm_extra_chunks {
                self.commit();
                return (TurnToken::EvTurnEnd, Some("eager_confirm_turn_end"));
            }
            if token == TurnToken::EvEager {
                return (TurnToken::BgSilent, Some("duplicate_eager_masked"));
            }
            return (token, None);
        }

        match token {
            TurnToken::EvEager => {
                self.arm();
                (token, None)
            }
            TurnToken::EvTaken | TurnToken::EvBackchannel | TurnToken::EvResumed => {
                self.n_no_onset = 0;
                (TurnToken::BgSpeak, Some("in_turn_event_masked"))
            }
            TurnToken::EvTurnEnd => {
                self.commit();
                (token, None)
            }
            _ if voice => {
                self.n_no_onset = 0;
                (token, None)
            }
            _ => {
                self.n_no_onset += 1;
                if self.max_silent_chunks > 0 && self.n_no_onset >= self.max_silent_chunks {
                    self.commit();
                    return (TurnToken::EvTurnEnd, Some("silence_timeout_turn_end"));
                }
                (token, None)
            }
        }
    }
}

/// Context reset recommendation emitted by [`SessionResetPolicy`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionReset {
    /// Reset reason (`"quiet"` or `"hard"`).
    pub reason: &'static str,
    /// Background token used to re-seed the reset context.
    pub prefix: TurnToken,
    /// Context chunks elapsed prior to reset.
    pub ctx_chunks: usize,
}

/// Soft quiet-boundary reset and hard context-length reset policy.
#[derive(Debug, Clone)]
pub struct SessionResetPolicy {
    hard_limit: usize,
    soft_limit: usize,
    quiet_chunks: usize,
    initial_state: TurnToken,
    ctx_chunks: usize,
    last_background: TurnToken,
}

impl SessionResetPolicy {
    /// Creates a validated reset policy.
    ///
    /// # Errors
    ///
    /// Returns [`FishAtdError::InvalidArg`] if `hard_limit <= soft_limit` or `initial_state` is
    /// not a background token.
    pub fn new(
        hard_limit: usize,
        soft_limit: usize,
        quiet_chunks: usize,
        initial_state: TurnToken,
    ) -> Result<Self> {
        if hard_limit <= soft_limit {
            return Err(FishAtdError::InvalidArg {
                field: "hard_limit",
                reason: format!("hard_limit ({hard_limit}) must exceed soft_limit ({soft_limit})"),
            });
        }
        if !initial_state.is_background() {
            return Err(FishAtdError::InvalidArg {
                field: "initial_state",
                reason: format!("initial_state {initial_state} must be a background token"),
            });
        }
        Ok(Self {
            hard_limit,
            soft_limit,
            quiet_chunks,
            initial_state,
            ctx_chunks: 0,
            last_background: initial_state,
        })
    }

    /// Resets context counter and seeds `last_background`.
    pub fn reset(&mut self, initial_state: Option<TurnToken>) {
        self.ctx_chunks = 0;
        self.last_background = initial_state.unwrap_or(self.initial_state);
    }

    /// Sets the current context chunk counter (used after preroll completes).
    pub const fn set_ctx_chunks(&mut self, ctx_chunks: usize) {
        self.ctx_chunks = ctx_chunks;
    }

    /// Advances the context counter after one session chunk and returns a [`SessionReset`] when
    /// a soft or hard context reset is due.
    pub fn check_after_chunk(
        &mut self,
        raw_token: TurnToken,
        no_turn: bool,
        n_no_onset: usize,
    ) -> Option<SessionReset> {
        if raw_token.is_background() {
            self.last_background = raw_token;
        }
        self.ctx_chunks += 1;
        let reason = if self.ctx_chunks >= self.hard_limit {
            "hard"
        } else if self.ctx_chunks > self.soft_limit && no_turn && n_no_onset >= self.quiet_chunks {
            "quiet"
        } else {
            return None;
        };
        let due = SessionReset {
            reason,
            prefix: self.last_background,
            ctx_chunks: self.ctx_chunks,
        };
        self.ctx_chunks = 0;
        Some(due)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn probs_with(entries: &[(TurnToken, f32)]) -> [f32; 8] {
        let mut p = [0.0_f32; 8];
        for &(tok, val) in entries {
            p[tok.index()] = val;
        }
        p
    }

    #[test]
    fn test_should_fire_two_chunk_aggregator_and_respect_voice_rearm() -> Result<()> {
        let mut agg = TwoChunkAggregator::new(AggregatorParams::default())?;
        // Two consecutive 0.35 chunks sum to 0.70 >= 0.60 -> fires EvEager!
        let (t0, r0) = agg.step(
            TurnToken::BgSilent,
            probs_with(&[(TurnToken::BgSilent, 0.65), (TurnToken::EvEager, 0.35)]),
        );
        assert_eq!(t0, TurnToken::BgSilent);
        assert_eq!(r0, None);

        let (t1, r1) = agg.step(
            TurnToken::BgSilent,
            probs_with(&[(TurnToken::BgSilent, 0.65), (TurnToken::EvEager, 0.35)]),
        );
        assert_eq!(t1, TurnToken::EvEager);
        assert_eq!(r1, Some("aggregator_fired"));

        // Immediately following chunk within cooldown tol=2 is suppressed.
        let (t2, r2) = agg.step(
            TurnToken::EvEager,
            probs_with(&[(TurnToken::EvEager, 0.7), (TurnToken::BgSilent, 0.3)]),
        );
        assert_eq!(t2, TurnToken::BgSilent);
        assert_eq!(r2, Some("aggregator_suppressed"));

        // Voice arrives -> re-arms EvEager so next eager can fire immediately.
        let (t3, _) = agg.step(
            TurnToken::BgSpeak,
            probs_with(&[(TurnToken::BgSpeak, 0.95)]),
        );
        assert_eq!(t3, TurnToken::BgSpeak);

        let (t4, r4) = agg.step(
            TurnToken::EvEager,
            probs_with(&[(TurnToken::EvEager, 0.75), (TurnToken::BgSilent, 0.25)]),
        );
        assert_eq!(t4, TurnToken::EvEager);
        assert_eq!(r4, None);
        Ok(())
    }

    #[test]
    fn test_should_enforce_turn_state_machine_grammar_and_confirmations() {
        let mut sm = TurnStateMachine::new(2, 6, 1);
        // Orphan eager before any voice is dropped.
        assert_eq!(
            sm.step(TurnToken::EvEager),
            (TurnToken::BgSilent, Some("orphan_eager_dropped"))
        );
        // Caller takes turn.
        assert_eq!(sm.step(TurnToken::EvTaken), (TurnToken::EvTaken, None));
        assert!(sm.in_turn());
        // Duplicate turn_taken while in turn is masked to BgSpeak.
        assert_eq!(
            sm.step(TurnToken::EvTaken),
            (TurnToken::BgSpeak, Some("in_turn_event_masked"))
        );
        // Eager armed, then caller resumes with BgSpeak -> rewritten to EvResumed.
        assert_eq!(sm.step(TurnToken::EvEager), (TurnToken::EvEager, None));
        assert!(sm.is_pending_eager());
        assert_eq!(
            sm.step(TurnToken::BgSpeak),
            (TurnToken::EvResumed, Some("resumed_written"))
        );
        assert!(!sm.is_pending_eager());

        // Eager armed again, followed by k_confirm + confirm_extra_chunks = 3 silent chunks -> auto
        // EvTurnEnd.
        assert_eq!(sm.step(TurnToken::EvEager), (TurnToken::EvEager, None));
        assert_eq!(sm.step(TurnToken::BgSilent), (TurnToken::BgSilent, None));
        assert_eq!(
            sm.step(TurnToken::EvEager),
            (TurnToken::BgSilent, Some("duplicate_eager_masked"))
        );
        assert_eq!(
            sm.step(TurnToken::BgSilent),
            (TurnToken::EvTurnEnd, Some("eager_confirm_turn_end"))
        );
        assert!(!sm.in_turn());
    }

    #[test]
    fn test_should_trigger_soft_quiet_and_hard_session_resets() -> Result<()> {
        let mut pol = SessionResetPolicy::new(10, 5, 2, TurnToken::BgSilent)?;
        for _ in 0..5 {
            assert!(
                pol.check_after_chunk(TurnToken::BgSilent, true, 2)
                    .is_none()
            );
        }
        // Chunk 6 > soft_limit(5), no_turn=true, n_no_onset=2 >= quiet_chunks(2) -> quiet reset.
        let due = pol.check_after_chunk(TurnToken::BgSilent, true, 2);
        assert_eq!(
            due,
            Some(SessionReset {
                reason: "quiet",
                prefix: TurnToken::BgSilent,
                ctx_chunks: 6,
            })
        );
        // Active turn prevents soft reset until hard_limit(10).
        for _ in 0..9 {
            assert!(
                pol.check_after_chunk(TurnToken::BgSpeak, false, 0)
                    .is_none()
            );
        }
        let hard = pol.check_after_chunk(TurnToken::BgSpeak, false, 0);
        assert_eq!(
            hard,
            Some(SessionReset {
                reason: "hard",
                prefix: TurnToken::BgSpeak,
                ctx_chunks: 10,
            })
        );
        Ok(())
    }
}

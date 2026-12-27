//! Explicit strong-typed session isolation ([`NemotronSessionId`]) and 8-dimensional Full
//! Lifecycle Closure state machine ([`SessionState`]) for `tensa-nemotron` (`clade:RFC-160`).
#![forbid(unsafe_code)]

use std::fmt;

/// Strongly typed conversation session identifier ensuring mutable live Mamba-2 + KV states are
/// never accidentally shared across distinct conversations or clients.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct NemotronSessionId(String);

impl NemotronSessionId {
    /// Creates a session identifier from an explicit caller-provided key.
    #[must_use]
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    /// Borrowed string key.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Default for NemotronSessionId {
    fn default() -> Self {
        Self("default".to_owned())
    }
}

impl fmt::Display for NemotronSessionId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Single-source-of-truth lifecycle state of an active `NemotronChatModel` execution slot.
///
/// Enforces strict state transitions so cancelled prefills, mid-decode faults, or NaN/Inf
/// outputs can never leak ghost recurrent Mamba-2 state into subsequent turns or into the
/// [`crate::prefix_cache::NemotronPrefixCache`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum SessionState {
    /// Clean idle state ready to accept a new turn or continue the active session.
    #[default]
    Idle,
    /// Actively executing chunked prompt prefill.
    Prefilling,
    /// Actively executing autoregressive token decoding.
    Decoding,
    /// Last turn was cooperatively cancelled; live cache has been invalidated.
    Cancelled,
    /// Last turn hit a numerical (`NaN`/`Inf`) or backend fault; live cache must be reset before
    /// any further use.
    Poisoned(String),
}

impl SessionState {
    /// Returns `true` if the live cache is guaranteed uncorrupted and eligible for in-place
    /// continuation within the same [`NemotronSessionId`].
    #[must_use]
    pub const fn is_live_reusable(&self) -> bool {
        matches!(self, Self::Idle)
    }

    /// Returns `true` if the slot requires a full cache reset before executing any forward pass.
    #[must_use]
    pub const fn needs_reset(&self) -> bool {
        matches!(
            self,
            Self::Cancelled | Self::Poisoned(_) | Self::Prefilling | Self::Decoding
        )
    }
}

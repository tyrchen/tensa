//! Full-lifecycle resource closure contracts (`clade:DES-504`).
//!
//! Encodes the mandatory 6-stage lifecycle invariant across Tensa devices, allocators, trainers,
//! and stateful runtimes:
//! **Construct & Validate → Execute → Flush/Sync → Persist/Resume → Reclaim → Zero-Leak Verify**.
#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

use crate::types::ByteSize;

/// Point-in-time snapshot of live and cached device memory held by a resource manager.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LiveResourceSnapshot {
    /// Bytes currently referenced by live allocations.
    pub live_bytes: ByteSize,
    /// Peak live bytes observed over the lifetime of this resource manager.
    pub peak_live_bytes: ByteSize,
    /// Bytes currently retained idle in free-list caches.
    pub cached_bytes: ByteSize,
    /// Number of allocations served directly from cache (zero OS/driver allocation).
    pub cache_hits: u64,
    /// Number of allocations requiring a fresh OS/driver allocation.
    pub cache_misses: u64,
}

impl LiveResourceSnapshot {
    /// Returns `true` when every live allocation and cached idle buffer has been fully reclaimed
    /// (`live_bytes == 0 && cached_bytes == 0`).
    #[inline]
    #[must_use]
    pub const fn is_fully_reclaimed(&self) -> bool {
        self.live_bytes.bytes() == 0 && self.cached_bytes.bytes() == 0
    }

    /// Cache reuse ratio in `0.0..=100.0`.
    #[must_use]
    pub fn hit_rate_pct(&self) -> f64 {
        let total = self.cache_hits.saturating_add(self.cache_misses);
        if total == 0 {
            0.0
        } else {
            100.0 * (self.cache_hits as f64) / (total as f64)
        }
    }
}

/// Unified resource lifecycle contract implemented by compute devices and runtime arenas.
///
/// Guarantees a clean, leak-free shutdown path:
/// 1. [`Self::flush_pending`] commits and drains all queued async GPU/CPU work;
/// 2. [`Self::reclaim_idle`] releases all cached free-list memory back to the OS/driver;
/// 3. [`Self::resource_snapshot`] verifies zero leaked bytes once caller handles drop.
pub trait ResourceLifecycle {
    /// Error type returned when flushing pending device operations fails.
    type Error;

    /// Synchronizes and drains all pending asynchronous work on this resource.
    ///
    /// # Errors
    /// Propagates execution or synchronization failures.
    fn flush_pending(&self) -> Result<(), Self::Error>;

    /// Flushes pending work and releases all idle cached buffers back to the OS / GPU driver.
    ///
    /// # Errors
    /// Propagates flush errors before cache eviction.
    fn reclaim_idle(&self) -> Result<(), Self::Error>;

    /// Returns a point-in-time [`LiveResourceSnapshot`] for telemetry and zero-leak assertions.
    fn resource_snapshot(&self) -> LiveResourceSnapshot;
}

/// Explicit lifecycle state machine for long-lived trainers, sessions, and background workers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LifecycleState {
    /// Validated and allocated, ready to run.
    Initialized,
    /// Actively executing steps or serving requests.
    Running,
    /// Cleanly checkpointed and paused, resumable.
    Checkpointed,
    /// Cancelled or stopped early with resources being drained.
    Cancelled,
    /// Completed and verified with all transient resources reclaimed.
    Closed,
}

impl LifecycleState {
    /// Returns `true` when the transition `self -> next` obeys the valid lifecycle state machine.
    #[must_use]
    pub const fn can_transition_to(self, next: Self) -> bool {
        matches!(
            (self, next),
            (
                Self::Initialized,
                Self::Running | Self::Cancelled | Self::Closed
            ) | (
                Self::Running,
                Self::Checkpointed | Self::Cancelled | Self::Closed
            ) | (
                Self::Checkpointed,
                Self::Running | Self::Cancelled | Self::Closed
            ) | (Self::Cancelled, Self::Closed)
        )
    }
}

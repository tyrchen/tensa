//! Zero-implicit-D2H synchronization audit guard (`clade:DES-545` §2.1, `clade:RFC-164`).
//!
//! Every backend `read_device_bytes_at` call records into both a thread-local counter (for
//! isolated per-step / per-test assertions) and a process-wide atomic total. Training steps and
//! CUDA graph capture scopes enter a [`SyncAuditGuard`] to guarantee zero accidental device-to-host
//! stalls on non-logging steps.
#![forbid(unsafe_code)]

use std::{
    cell::Cell,
    sync::{
        OnceLock,
        atomic::{AtomicU64, Ordering},
    },
};

use crate::error::{BackendError, Result};

/// Environment variable configuring the default process-wide [`SyncAuditMode`] (`off`, `count`,
/// `warn`, `error` / `panic`).
pub const SYNC_AUDIT_ENV: &str = "TENSA_SYNC_AUDIT";

/// Policy controlling how [`record_d2h_sync`] responds to a host readback.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SyncAuditMode {
    /// No warnings or errors; counters still record when a guard is active.
    #[default]
    Off,
    /// Count D2H syncs silently so callers can inspect [`SyncAuditGuard::delta`] or call
    /// [`SyncAuditGuard::assert_zero_syncs`].
    CountOnly,
    /// Emit a structured `tracing::warn!` on every D2H readback and keep counting.
    Warn,
    /// Immediately reject any D2H readback with [`BackendError::UnexpectedHostSync`].
    Error,
}

impl SyncAuditMode {
    /// Parses a case-insensitive mode token (`off`, `count`, `warn`, `error`, `panic`).
    /// Unknown values fall back to [`Self::Off`].
    #[must_use]
    pub fn from_env_str(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "count" | "count_only" | "countonly" => Self::CountOnly,
            "warn" => Self::Warn,
            "error" | "panic" | "strict" => Self::Error,
            _ => Self::Off,
        }
    }
}

/// Snapshot of D2H host synchronization calls and transferred bytes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SyncAuditSnapshot {
    /// Number of non-empty device-to-host readback calls.
    pub d2h_calls: u64,
    /// Cumulative bytes copied from device to host.
    pub d2h_bytes: u64,
}

impl SyncAuditSnapshot {
    /// Computes the saturating delta `self - baseline`.
    #[inline]
    #[must_use]
    pub const fn saturating_sub(self, baseline: Self) -> Self {
        Self {
            d2h_calls: self.d2h_calls.saturating_sub(baseline.d2h_calls),
            d2h_bytes: self.d2h_bytes.saturating_sub(baseline.d2h_bytes),
        }
    }
}

static GLOBAL_D2H_CALLS: AtomicU64 = AtomicU64::new(0);
static GLOBAL_D2H_BYTES: AtomicU64 = AtomicU64::new(0);
static ENV_DEFAULT_MODE: OnceLock<SyncAuditMode> = OnceLock::new();

#[inline]
fn env_default_mode() -> SyncAuditMode {
    *ENV_DEFAULT_MODE.get_or_init(|| {
        std::env::var(SYNC_AUDIT_ENV)
            .map(|v| SyncAuditMode::from_env_str(&v))
            .unwrap_or(SyncAuditMode::Off)
    })
}

thread_local! {
    static THREAD_D2H_CALLS: Cell<u64> = const { Cell::new(0) };
    static THREAD_D2H_BYTES: Cell<u64> = const { Cell::new(0) };
    static THREAD_LAST_CALLER: Cell<&'static str> = const { Cell::new("unknown") };
    static THREAD_MODE_OVERRIDE: Cell<Option<SyncAuditMode>> = const { Cell::new(None) };
}

/// Returns the process-wide cumulative D2H synchronization counters across all threads.
#[must_use]
pub fn global_d2h_sync_snapshot() -> SyncAuditSnapshot {
    SyncAuditSnapshot {
        d2h_calls: GLOBAL_D2H_CALLS.load(Ordering::Relaxed),
        d2h_bytes: GLOBAL_D2H_BYTES.load(Ordering::Relaxed),
    }
}

/// Returns the calling thread's cumulative D2H synchronization counters.
#[must_use]
pub fn thread_d2h_sync_snapshot() -> SyncAuditSnapshot {
    SyncAuditSnapshot {
        d2h_calls: THREAD_D2H_CALLS.with(Cell::get),
        d2h_bytes: THREAD_D2H_BYTES.with(Cell::get),
    }
}

/// Returns the effective [`SyncAuditMode`] for the calling thread.
#[inline]
#[must_use]
pub fn current_sync_audit_mode() -> SyncAuditMode {
    THREAD_MODE_OVERRIDE
        .with(Cell::get)
        .unwrap_or_else(env_default_mode)
}

/// Records a non-empty device-to-host readback of `bytes` from `caller`.
///
/// Backends MUST invoke this inside `read_device_bytes_at` after validating buffer bounds (so
/// out-of-bounds validation errors are not masked by sync-audit rejections).
///
/// # Errors
///
/// Returns [`BackendError::UnexpectedHostSync`] when the active thread mode is
/// [`SyncAuditMode::Error`].
#[inline]
pub fn record_d2h_sync(bytes: usize, caller: &'static str) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    let bytes_u64 = u64::try_from(bytes).unwrap_or(u64::MAX);
    GLOBAL_D2H_CALLS.fetch_add(1, Ordering::Relaxed);
    GLOBAL_D2H_BYTES.fetch_add(bytes_u64, Ordering::Relaxed);
    THREAD_D2H_CALLS.with(|c| c.set(c.get().saturating_add(1)));
    THREAD_D2H_BYTES.with(|b| b.set(b.get().saturating_add(bytes_u64)));
    THREAD_LAST_CALLER.with(|last| last.set(caller));

    match current_sync_audit_mode() {
        SyncAuditMode::Off | SyncAuditMode::CountOnly => Ok(()),
        SyncAuditMode::Warn => {
            tracing::warn!(
                caller,
                bytes,
                "unexpected device-to-host synchronization recorded under SYNC_AUDIT"
            );
            Ok(())
        }
        SyncAuditMode::Error => Err(BackendError::UnexpectedHostSync {
            caller,
            bytes,
            calls: 1,
        }),
    }
}

/// RAII scope guard that activates a [`SyncAuditMode`] on the current thread and tracks the exact
/// delta of D2H synchronizations occurring while alive.
#[derive(Debug)]
pub struct SyncAuditGuard {
    prev_override: Option<SyncAuditMode>,
    baseline: SyncAuditSnapshot,
}

impl SyncAuditGuard {
    /// Activates `mode` on the calling thread and snapshots the thread-local baseline counters.
    #[must_use]
    pub fn enter(mode: SyncAuditMode) -> Self {
        let prev_override = THREAD_MODE_OVERRIDE.with(|m| m.replace(Some(mode)));
        let baseline = thread_d2h_sync_snapshot();
        Self {
            prev_override,
            baseline,
        }
    }

    /// Returns D2H synchronization calls and bytes recorded on this thread since entering the
    /// guard.
    #[must_use]
    pub fn delta(&self) -> SyncAuditSnapshot {
        thread_d2h_sync_snapshot().saturating_sub(self.baseline)
    }

    /// Asserts that zero D2H synchronizations occurred on this thread since entering the guard.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::UnexpectedHostSync`] reporting the call count, bytes transferred,
    /// and most recent caller site.
    pub fn assert_zero_syncs(&self) -> Result<()> {
        let diff = self.delta();
        if diff.d2h_calls == 0 {
            return Ok(());
        }
        let caller = THREAD_LAST_CALLER.with(Cell::get);
        Err(BackendError::UnexpectedHostSync {
            caller,
            bytes: usize::try_from(diff.d2h_bytes).unwrap_or(usize::MAX),
            calls: diff.d2h_calls,
        })
    }
}

impl Drop for SyncAuditGuard {
    fn drop(&mut self) {
        THREAD_MODE_OVERRIDE.with(|m| m.set(self.prev_override));
    }
}

#[cfg(test)]
mod tests {
    use super::{
        SyncAuditGuard, SyncAuditMode, current_sync_audit_mode, global_d2h_sync_snapshot,
        record_d2h_sync,
    };
    use crate::error::BackendError;

    #[test]
    fn test_should_parse_sync_audit_env_modes() {
        assert_eq!(SyncAuditMode::from_env_str("off"), SyncAuditMode::Off);
        assert_eq!(
            SyncAuditMode::from_env_str("COUNT"),
            SyncAuditMode::CountOnly
        );
        assert_eq!(SyncAuditMode::from_env_str("warn"), SyncAuditMode::Warn);
        assert_eq!(SyncAuditMode::from_env_str("error"), SyncAuditMode::Error);
        assert_eq!(SyncAuditMode::from_env_str("panic"), SyncAuditMode::Error);
        assert_eq!(SyncAuditMode::from_env_str("nonsense"), SyncAuditMode::Off);
    }

    #[test]
    fn test_should_count_and_assert_zero_syncs_per_thread() {
        let g = SyncAuditGuard::enter(SyncAuditMode::CountOnly);
        assert_eq!(current_sync_audit_mode(), SyncAuditMode::CountOnly);
        // Zero-byte reads are ignored.
        record_d2h_sync(0, "noop").expect("zero bytes ignored");
        assert!(g.assert_zero_syncs().is_ok());
        assert_eq!(g.delta().d2h_calls, 0);

        let before_global = global_d2h_sync_snapshot();
        record_d2h_sync(16, "test::readback").expect("count_only allows sync");
        let diff = g.delta();
        assert_eq!(diff.d2h_calls, 1);
        assert_eq!(diff.d2h_bytes, 16);
        assert!(global_d2h_sync_snapshot().d2h_calls > before_global.d2h_calls);

        let err = g
            .assert_zero_syncs()
            .expect_err("must report unexpected sync");
        assert!(matches!(
            err,
            BackendError::UnexpectedHostSync {
                caller: "test::readback",
                bytes: 16,
                calls: 1,
            }
        ));
    }

    #[test]
    fn test_should_reject_immediately_in_error_mode_and_restore_on_drop() {
        {
            let _outer = SyncAuditGuard::enter(SyncAuditMode::CountOnly);
            {
                let _strict = SyncAuditGuard::enter(SyncAuditMode::Error);
                let err = record_d2h_sync(4, "strict::item_f32")
                    .expect_err("Error mode must immediately fail");
                assert!(matches!(
                    err,
                    BackendError::UnexpectedHostSync {
                        caller: "strict::item_f32",
                        bytes: 4,
                        calls: 1,
                    }
                ));
            }
            assert_eq!(current_sync_audit_mode(), SyncAuditMode::CountOnly);
            record_d2h_sync(8, "outer::ok").expect("restored CountOnly mode");
        }
        assert_ne!(current_sync_audit_mode(), SyncAuditMode::Error);
    }
}

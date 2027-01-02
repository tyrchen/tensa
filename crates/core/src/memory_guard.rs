//! System memory telemetry, safety-headroom policy, and zero-`unsafe` cross-process `flock`
//! reservation ledger (`clade:RFC-169`, `clade:DES-577`).
//!
//! Prevents Apple Silicon unified-memory / GPU wired-memory exhaustion (which can trigger macOS
//! WindowServer watchdog reboots) and CUDA VRAM OOM across concurrent `tensa` processes.
#![forbid(unsafe_code)]

use std::{
    collections::HashSet,
    fmt,
    fs::{File, OpenOptions},
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::{
        Mutex, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
    time::{SystemTime, UNIX_EPOCH},
};

use serde::{Deserialize, Serialize};

use crate::error::{BackendError, InsufficientMemoryError, Result};

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * MIB;

/// Default minimum buffer size (`16 MiB`) that triggers live system memory checks inside backend
/// allocators (`clade:DES-577`). Small allocations bypass OS syscalls on hot paths.
pub const DEFAULT_LARGE_ALLOC_GUARD_BYTES: u64 = 16 * MIB;

/// Environment variable to disable memory protection for explicit debugging (`"off"` / `"0"`).
pub const MEMORY_GUARD_ENV: &str = "TENSA_MEMORY_GUARD";

/// Environment variable overriding the cross-process runtime directory (reservations & sockets).
pub const RUNTIME_DIR_ENV: &str = "TENSA_RUNTIME_DIR";

static GLOBAL_LOCK_MUTEX: OnceLock<Mutex<()>> = OnceLock::new();
static RESERVATION_SEQ: AtomicU64 = AtomicU64::new(1);

fn process_mutex() -> &'static Mutex<()> {
    GLOBAL_LOCK_MUTEX.get_or_init(|| Mutex::new(()))
}

/// Live OS memory pressure level (maps macOS `kern.memorystatus_vm_pressure_level`).
#[derive(
    Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum MemoryPressure {
    /// Normal memory availability (`level <= 1`).
    #[default]
    Normal,
    /// Elevated memory pressure (`level == 2`): reject new large model loads/allocations.
    Warning,
    /// Severe memory pressure (`level >= 4`): reject all guarded allocations immediately.
    Critical,
}

impl MemoryPressure {
    /// Canonical lowercase label for logs, JSON APIs, and errors.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::Warning => "warning",
            Self::Critical => "critical",
        }
    }

    /// Maps macOS `kern.memorystatus_vm_pressure_level` (`1=normal, 2=warn, 4=critical`).
    #[must_use]
    pub const fn from_macos_level(level: u32) -> Self {
        match level {
            0 | 1 => Self::Normal,
            2 | 3 => Self::Warning,
            _ => Self::Critical,
        }
    }
}

impl fmt::Display for MemoryPressure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Live host and GPU memory telemetry sampled from the OS and GPU driver.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MemoryTelemetry {
    /// Total physical RAM (unified memory) or GPU VRAM in bytes.
    pub total_bytes: u64,
    /// Bytes currently available / reclaimable without heavy swap thrashing.
    pub available_bytes: u64,
    /// Global wired memory bytes (`wire_count * page_size` on macOS; `0` on discrete GPUs).
    pub wired_bytes: u64,
    /// Effective upper limit for GPU wired memory (`0` when not applicable).
    pub wired_limit_bytes: u64,
    /// GPU bytes currently allocated by this process.
    pub device_allocated_bytes: u64,
    /// Hardware recommended maximum working set in bytes.
    pub recommended_working_set_bytes: u64,
    /// Current OS memory pressure tier.
    pub pressure: MemoryPressure,
    /// `true` on Apple Silicon / unified-memory hosts where CPU and GPU share physical DRAM.
    pub unified_memory: bool,
}

/// Configurable safety-margin policy enforced before large allocations and model loads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryPolicy {
    /// Minimum OS reserve on hosts with `>= 4 GiB` RAM (default `2 GiB`).
    pub min_os_reserve_bytes: u64,
    /// Maximum OS reserve cap (default `8 GiB`).
    pub max_os_reserve_bytes: u64,
    /// Percentage of `total_bytes` reserved for the OS & desktop compositor (default `12%`).
    pub os_reserve_pct: u64,
    /// Maximum extra wired reserve kept below `wired_limit_bytes` (default `2 GiB`).
    pub max_wired_reserve_bytes: u64,
    /// Minimum allocation size (`bytes`) that triggers live checks in low-level allocators.
    pub large_alloc_guard_bytes: u64,
}

impl Default for MemoryPolicy {
    fn default() -> Self {
        Self {
            min_os_reserve_bytes: 2 * GIB,
            max_os_reserve_bytes: 8 * GIB,
            os_reserve_pct: 12,
            max_wired_reserve_bytes: 2 * GIB,
            large_alloc_guard_bytes: DEFAULT_LARGE_ALLOC_GUARD_BYTES,
        }
    }
}

impl MemoryPolicy {
    /// Returns `false` only when `TENSA_MEMORY_GUARD` is explicitly set to `"off"` or `"0"`.
    #[must_use]
    pub fn is_enabled() -> bool {
        !matches!(
            std::env::var(MEMORY_GUARD_ENV)
                .ok()
                .map(|v| v.trim().to_ascii_lowercase())
                .as_deref(),
            Some("off" | "0" | "false" | "disabled")
        )
    }

    /// Computes bytes permanently reserved for the OS, WindowServer, and kernel subsystems on
    /// unified-memory hosts (`unified_memory == true`).
    #[must_use]
    pub fn os_reserve_bytes(&self, total_bytes: u64) -> u64 {
        if total_bytes == 0 {
            return 0;
        }
        // Small synthetic/test budgets (< 4 GiB) use proportional reserve so unit tests stay exact.
        if total_bytes < 4 * GIB {
            return total_bytes.saturating_mul(self.os_reserve_pct) / 100;
        }
        let pct = total_bytes.saturating_mul(self.os_reserve_pct) / 100;
        pct.clamp(self.min_os_reserve_bytes, self.max_os_reserve_bytes)
    }

    /// Computes driver/context safety margin reserved on discrete GPUs (`unified_memory == false`,
    /// e.g. NVIDIA CUDA).
    ///
    /// Discrete GPUs do not share VRAM with the host OS or desktop compositor, so only a small
    /// safety margin (`min(256 MiB, total / 64)`) is reserved rather than the 12% unified-memory
    /// OS headroom.
    #[must_use]
    pub fn discrete_vram_reserve_bytes(&self, total_bytes: u64) -> u64 {
        if total_bytes == 0 {
            return 0;
        }
        (total_bytes / 64).min(256 * MIB)
    }

    /// Computes wired-memory safety margin reserved below `wired_limit_bytes`.
    #[must_use]
    pub fn wired_reserve_bytes(&self, total_bytes: u64) -> u64 {
        if total_bytes == 0 {
            return 0;
        }
        let eighth = total_bytes / 8;
        eighth.min(self.max_wired_reserve_bytes)
    }

    /// Computes remaining wired headroom before hitting the effective GPU wired ceiling.
    #[must_use]
    pub fn wired_headroom_bytes(&self, telemetry: &MemoryTelemetry) -> u64 {
        if !telemetry.unified_memory || telemetry.wired_limit_bytes == 0 {
            return u64::MAX;
        }
        let reserve = self.wired_reserve_bytes(telemetry.total_bytes);
        telemetry
            .wired_limit_bytes
            .saturating_sub(telemetry.wired_bytes.saturating_add(reserve))
    }

    /// Computes bytes that may safely be allocated right now without violating OS reserve,
    /// wired ceiling, memory pressure, or active peer process reservations.
    #[must_use]
    pub fn safe_available_bytes(
        &self,
        telemetry: &MemoryTelemetry,
        peer_reserved_bytes: u64,
    ) -> u64 {
        if telemetry.pressure >= MemoryPressure::Warning {
            return 0;
        }
        let reserve = if telemetry.unified_memory {
            self.os_reserve_bytes(telemetry.total_bytes)
        } else {
            self.discrete_vram_reserve_bytes(telemetry.total_bytes)
        };
        let avail_after_reserve = telemetry.available_bytes.saturating_sub(reserve);
        let wired_headroom = self.wired_headroom_bytes(telemetry);
        avail_after_reserve
            .min(wired_headroom)
            .saturating_sub(peer_reserved_bytes)
    }

    /// Validates whether `needed_bytes` can be safely allocated given `telemetry` and
    /// `peer_reserved_bytes`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InsufficientMemory`] if memory pressure is elevated or the
    /// requested bytes exceed safe available memory or wired headroom.
    pub fn check_alloc(
        &self,
        telemetry: &MemoryTelemetry,
        needed_bytes: u64,
        peer_reserved_bytes: u64,
        reason: &str,
    ) -> Result<()> {
        if needed_bytes == 0 {
            return Ok(());
        }
        if !Self::is_enabled() {
            tracing::warn!(
                reason,
                needed_bytes,
                "TENSA_MEMORY_GUARD=off; bypassing memory safety check"
            );
            return Ok(());
        }
        let safe_avail = self.safe_available_bytes(telemetry, peer_reserved_bytes);
        if telemetry.pressure >= MemoryPressure::Warning || needed_bytes > safe_avail {
            return Err(BackendError::InsufficientMemory(Box::new(
                InsufficientMemoryError {
                    needed_bytes,
                    available_bytes: safe_avail,
                    total_bytes: telemetry.total_bytes,
                    wired_bytes: telemetry.wired_bytes,
                    wired_limit_bytes: telemetry.wired_limit_bytes,
                    pressure: telemetry.pressure.as_str().to_owned(),
                    reason: reason.to_owned(),
                },
            )));
        }
        Ok(())
    }

    /// Validates whether `wire_bytes` can safely be pinned via `MTLResidencySet::requestResidency`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InsufficientMemory`] if pinning would breach the wired ceiling or
    /// memory pressure is not normal.
    pub fn check_wiring(&self, telemetry: &MemoryTelemetry, wire_bytes: u64) -> Result<()> {
        if wire_bytes == 0 || !telemetry.unified_memory || telemetry.wired_limit_bytes == 0 {
            return Ok(());
        }
        if !Self::is_enabled() {
            return Ok(());
        }
        let headroom = self.wired_headroom_bytes(telemetry);
        if telemetry.pressure >= MemoryPressure::Warning || wire_bytes > headroom {
            return Err(BackendError::InsufficientMemory(Box::new(
                InsufficientMemoryError {
                    needed_bytes: wire_bytes,
                    available_bytes: headroom,
                    total_bytes: telemetry.total_bytes,
                    wired_bytes: telemetry.wired_bytes,
                    wired_limit_bytes: telemetry.wired_limit_bytes,
                    pressure: telemetry.pressure.as_str().to_owned(),
                    reason: "MTLResidencySet::requestResidency".to_owned(),
                },
            )));
        }
        Ok(())
    }
}

/// On-disk JSON payload stored inside each live `<pid>-<seq>.res.lock` file.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ReservationRecord {
    /// Owning process ID.
    pub pid: u32,
    /// Reserved bytes not yet fully reflected in OS counters (or held by a shared mapping).
    pub bytes: u64,
    /// Human-readable operation or model identifier.
    pub label: String,
    /// Optional content-addressed shared arena key (`clade:DES-577` Scheme B).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shared_key: Option<String>,
    /// Unix epoch timestamp (seconds) when the reservation was created.
    pub created_at_unix_s: u64,
}

/// Aggregated view of live peer reservations discovered in the cross-process ledger.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PeerReservationSummary {
    /// Total bytes reserved by live peer processes (deduplicating identical `shared_key`s).
    pub total_peer_reserved_bytes: u64,
    /// Set of `shared_key`s currently mapped/reserved by live peer processes.
    pub active_shared_keys: HashSet<String>,
    /// Number of active reservation locks held by peer processes.
    pub active_peer_count: usize,
    /// Individual live peer records for diagnostics.
    pub records: Vec<ReservationRecord>,
}

/// RAII handle holding an OS `flock`-backed cross-process memory reservation.
///
/// Dropping this handle (or process crash / `SIGKILL`) immediately releases the underlying OS
/// file lock so peers never observe stale deadlocks.
#[allow(clippy::disallowed_types)]
pub struct MemoryReservation {
    path: PathBuf,
    record: ReservationRecord,
    // Kept open for the entire lifetime of the reservation so the OS holds the exclusive flock.
    _lock_file: File,
}

impl fmt::Debug for MemoryReservation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MemoryReservation")
            .field("path", &self.path)
            .field("record", &self.record)
            .finish()
    }
}

impl MemoryReservation {
    /// Returns the immutable reservation metadata record.
    #[must_use]
    pub const fn record(&self) -> &ReservationRecord {
        &self.record
    }

    /// Bytes counted by this reservation (`0` when deduplicated against an existing shared
    /// mapping).
    #[must_use]
    pub const fn reserved_bytes(&self) -> u64 {
        self.record.bytes
    }
}

impl Drop for MemoryReservation {
    #[allow(clippy::disallowed_methods)]
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Cross-process memory admission controller using zero-`unsafe` OS `File::lock` / `try_lock`.
#[derive(Debug, Clone)]
pub struct CrossProcessMemoryGuard {
    dir: PathBuf,
    policy: MemoryPolicy,
}

impl Default for CrossProcessMemoryGuard {
    fn default() -> Self {
        Self::new(Self::default_dir(), MemoryPolicy::default())
    }
}

impl CrossProcessMemoryGuard {
    /// Resolves the default reservations directory (`$TENSA_RUNTIME_DIR/reservations` or
    /// `$HOME/.tensa/reservations`).
    #[must_use]
    pub fn default_dir() -> PathBuf {
        if let Ok(override_dir) = std::env::var(RUNTIME_DIR_ENV) {
            let trimmed = override_dir.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed).join("reservations");
            }
        }
        let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_owned());
        PathBuf::from(home).join(".tensa").join("reservations")
    }

    /// Creates a guard operating in `dir` with `policy`.
    #[must_use]
    pub const fn new(dir: PathBuf, policy: MemoryPolicy) -> Self {
        Self { dir, policy }
    }

    /// Returns the configured [`MemoryPolicy`].
    #[must_use]
    pub const fn policy(&self) -> MemoryPolicy {
        self.policy
    }

    /// Returns the reservation directory path.
    #[must_use]
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Inspects all currently live peer reservations (automatically pruning dead/crashed files).
    #[must_use]
    #[allow(clippy::disallowed_methods)]
    pub fn inspect_peers(&self) -> PeerReservationSummary {
        let Ok(_proc_guard) = process_mutex().lock() else {
            return PeerReservationSummary::default();
        };
        self.scan_peers_unlocked()
    }

    /// Atomically checks live `telemetry` + peer reservations and acquires a cross-process
    /// [`MemoryReservation`] serialized by `global.lock`.
    ///
    /// When `shared_key` is `Some(k)` and another live process already holds `k`, the incremental
    /// physical memory charge is `0` bytes (cross-process read-only physical page sharing).
    ///
    /// Returns `Ok(None)` if the reservation directory is not writable (e.g. a read-only sandbox),
    /// after still enforcing the single-process `telemetry` check.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InsufficientMemory`] if the reservation cannot fit safely.
    #[allow(clippy::disallowed_methods, clippy::disallowed_types)]
    pub fn reserve(
        &self,
        telemetry: Option<&MemoryTelemetry>,
        needed_bytes: u64,
        label: &str,
        shared_key: Option<&str>,
    ) -> Result<Option<MemoryReservation>> {
        let _proc_guard = process_mutex()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        if let Err(err) = std::fs::create_dir_all(&self.dir) {
            tracing::warn!(
                dir = %self.dir.display(),
                error = %err,
                "failed to create cross-process reservation dir; enforcing local telemetry only"
            );
            if let Some(tel) = telemetry {
                self.policy.check_alloc(tel, needed_bytes, 0, label)?;
            }
            return Ok(None);
        }

        let global_lock_path = self.dir.join("global.lock");
        let global_file = match OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&global_lock_path)
        {
            Ok(f) => f,
            Err(err) => {
                tracing::warn!(
                    path = %global_lock_path.display(),
                    error = %err,
                    "failed to open cross-process global.lock; enforcing local telemetry only"
                );
                if let Some(tel) = telemetry {
                    self.policy.check_alloc(tel, needed_bytes, 0, label)?;
                }
                return Ok(None);
            }
        };

        if let Err(err) = global_file.lock() {
            tracing::warn!(
                path = %global_lock_path.display(),
                error = %err,
                "failed to lock global.lock; enforcing local telemetry only"
            );
            if let Some(tel) = telemetry {
                self.policy.check_alloc(tel, needed_bytes, 0, label)?;
            }
            return Ok(None);
        }

        let peers = self.scan_peers_unlocked();
        let shared_already_resident =
            shared_key.is_some_and(|k| peers.active_shared_keys.contains(k));
        let incremental_bytes = if shared_already_resident {
            0
        } else {
            needed_bytes
        };

        if let Some(tel) = telemetry {
            self.policy.check_alloc(
                tel,
                incremental_bytes,
                peers.total_peer_reserved_bytes,
                label,
            )?;
        }

        let pid = std::process::id();
        let seq = RESERVATION_SEQ.fetch_add(1, Ordering::Relaxed);
        let res_path = self.dir.join(format!("{pid}-{seq}.res.lock"));
        let mut res_file = match OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(true)
            .open(&res_path)
        {
            Ok(f) => f,
            Err(err) => {
                tracing::warn!(
                    path = %res_path.display(),
                    error = %err,
                    "failed to create reservation file; proceeding without cross-process entry"
                );
                return Ok(None);
            }
        };

        if let Err(err) = res_file.try_lock() {
            tracing::warn!(
                path = %res_path.display(),
                error = %err,
                "failed to lock reservation file; proceeding without cross-process entry"
            );
            let _ = std::fs::remove_file(&res_path);
            return Ok(None);
        }

        let record = ReservationRecord {
            pid,
            bytes: incremental_bytes,
            label: label.to_owned(),
            shared_key: shared_key.map(ToOwned::to_owned),
            created_at_unix_s: unix_now_s(),
        };
        if let Ok(payload) = serde_json::to_vec(&record) {
            let _ = res_file.seek(SeekFrom::Start(0));
            let _ = res_file.write_all(&payload);
            let _ = res_file.flush();
        }

        // `global_file` drops here and releases `global.lock`, while `res_file` stays exclusively
        // locked inside the returned `MemoryReservation`.
        Ok(Some(MemoryReservation {
            path: res_path,
            record,
            _lock_file: res_file,
        }))
    }

    #[allow(clippy::disallowed_methods, clippy::disallowed_types)]
    fn scan_peers_unlocked(&self) -> PeerReservationSummary {
        let mut summary = PeerReservationSummary::default();
        let Ok(entries) = std::fs::read_dir(&self.dir) else {
            return summary;
        };
        let my_pid = std::process::id();
        let mut seen_shared_charged: HashSet<String> = HashSet::new();

        for entry in entries.flatten() {
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if !name.ends_with(".res.lock") {
                continue;
            }
            // Skip probing lock files created by this own process with `try_lock` (POSIX flock
            // on the same process via separate fd can behave subtly on some platforms, and our
            // own in-flight reservations are tracked separately or already counted).
            let is_own_prefix = name
                .split_once('-')
                .and_then(|(p, _)| p.parse::<u32>().ok())
                == Some(my_pid);
            let Ok(mut file) = OpenOptions::new().read(true).write(true).open(&path) else {
                continue;
            };
            if !is_own_prefix {
                match file.try_lock() {
                    Ok(()) => {
                        // Lock succeeded => previous owner died or exited cleanly. Remove stale
                        // file.
                        let _ = file.unlock();
                        let _ = std::fs::remove_file(&path);
                        continue;
                    }
                    Err(std::fs::TryLockError::WouldBlock) => {
                        // Owner is guaranteed alive by the kernel.
                    }
                    Err(std::fs::TryLockError::Error(_)) => {
                        continue;
                    }
                }
            }
            let mut buf = Vec::new();
            if file.read_to_end(&mut buf).is_err() {
                continue;
            }
            let Ok(rec) = serde_json::from_slice::<ReservationRecord>(&buf) else {
                if !is_own_prefix {
                    continue;
                }
                continue;
            };
            if let Some(ref key) = rec.shared_key {
                summary.active_shared_keys.insert(key.clone());
                if !is_own_prefix && seen_shared_charged.insert(key.clone()) {
                    summary.total_peer_reserved_bytes =
                        summary.total_peer_reserved_bytes.saturating_add(rec.bytes);
                }
            } else if !is_own_prefix {
                summary.total_peer_reserved_bytes =
                    summary.total_peer_reserved_bytes.saturating_add(rec.bytes);
            }
            if !is_own_prefix {
                summary.active_peer_count = summary.active_peer_count.saturating_add(1);
                summary.records.push(rec);
            }
        }
        summary
    }
}

/// Formats `bytes` as a compact GiB string (e.g. `"33.20 GiB"`).
#[must_use]
pub fn format_gib(bytes: u64) -> String {
    format!("{:.2} GiB", (bytes as f64) / (GIB as f64))
}

fn unix_now_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

#[cfg(test)]
#[allow(
    clippy::expect_used,
    clippy::disallowed_methods,
    clippy::disallowed_types
)]
mod tests {
    use super::*;

    fn sample_64g_telemetry(available_gib: u64, wired_gib: u64) -> MemoryTelemetry {
        MemoryTelemetry {
            total_bytes: 64 * GIB,
            available_bytes: available_gib * GIB,
            wired_bytes: wired_gib * GIB,
            wired_limit_bytes: 48 * GIB,
            device_allocated_bytes: 0,
            recommended_working_set_bytes: 48 * GIB,
            pressure: MemoryPressure::Normal,
            unified_memory: true,
        }
    }

    #[test]
    fn test_policy_enforces_os_reserve_wired_headroom_and_pressure() {
        let policy = MemoryPolicy::default();
        // 64 GiB -> 12% = 7.68 GiB OS reserve; 32 GiB avail -> ~24.32 GiB safe.
        let tel = sample_64g_telemetry(32, 6);
        let safe = policy.safe_available_bytes(&tel, 0);
        assert!(safe > 24 * GIB && safe < 25 * GIB, "safe={safe}");

        // 20 GiB fits; 33 GiB is rejected gracefully.
        assert!(policy.check_alloc(&tel, 20 * GIB, 0, "small_model").is_ok());
        let err = policy
            .check_alloc(&tel, 33 * GIB, 0, "qwen4-35b")
            .expect_err("33 GiB must be rejected when safe available is ~24 GiB");
        assert!(matches!(err, BackendError::InsufficientMemory(_)));

        // Warning / Critical pressure rejects all large allocations.
        let mut warn_tel = sample_64g_telemetry(40, 6);
        warn_tel.pressure = MemoryPressure::Warning;
        assert_eq!(policy.safe_available_bytes(&warn_tel, 0), 0);
        assert!(policy.check_alloc(&warn_tel, 100 * MIB, 0, "warn").is_err());

        // Wired headroom ceiling: 48 GiB limit - 44 GiB wired - 2 GiB reserve = 2 GiB headroom.
        let wired_tight = sample_64g_telemetry(40, 44);
        assert_eq!(policy.wired_headroom_bytes(&wired_tight), 2 * GIB);
        assert!(policy.check_wiring(&wired_tight, 3 * GIB).is_err());
        assert!(policy.check_wiring(&wired_tight, GIB).is_ok());
    }

    #[test]
    fn test_policy_uses_compact_reserve_on_discrete_gpu_and_preserves_unified_memory() {
        let policy = MemoryPolicy::default();

        // Discrete A100-40GB (39.50 GiB): reserves 256 MiB instead of 12% (4.74 GiB).
        let a100_40g = MemoryTelemetry {
            total_bytes: (39 * GIB) + (512 * MIB),
            available_bytes: (39 * GIB) + (512 * MIB),
            wired_bytes: 0,
            wired_limit_bytes: 0,
            device_allocated_bytes: 0,
            recommended_working_set_bytes: (39 * GIB) + (512 * MIB),
            pressure: MemoryPressure::Normal,
            unified_memory: false,
        };
        assert_eq!(
            policy.discrete_vram_reserve_bytes(a100_40g.total_bytes),
            256 * MIB
        );
        assert_eq!(
            policy.safe_available_bytes(&a100_40g, 0),
            a100_40g.available_bytes - 256 * MIB
        );
        // 38 GiB fits comfortably on discrete A100-40GB now (previously failed at 34.76 GiB!).
        assert!(
            policy
                .check_alloc(&a100_40g, 38 * GIB, 0, "discrete_training")
                .is_ok()
        );

        // Discrete 80GB GPU also caps driver reserve at 256 MiB (not 8 GiB).
        assert_eq!(policy.discrete_vram_reserve_bytes(80 * GIB), 256 * MIB);

        // Small synthetic discrete budget (1 GiB) scales down to total / 64 = 16 MiB.
        assert_eq!(policy.discrete_vram_reserve_bytes(GIB), 16 * MIB);

        // Apple Silicon unified memory retains the full 12% OS reserve unchanged.
        let unified = sample_64g_telemetry(32, 6);
        let unified_reserve = policy.os_reserve_bytes(unified.total_bytes);
        assert_eq!(unified_reserve, (64 * GIB * 12) / 100);
        assert_eq!(
            policy.safe_available_bytes(&unified, 0),
            32 * GIB - unified_reserve
        );
    }

    #[test]
    fn test_cross_process_reservation_ledger_cleans_stale_and_deduplicates_shared_keys() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let guard = CrossProcessMemoryGuard::new(tmp.path().to_path_buf(), MemoryPolicy::default());

        // Plant a stale (unlocked) peer lock file simulating a SIGKILLed process.
        let stale_path = tmp.path().join("999999-1.res.lock");
        let stale_rec = ReservationRecord {
            pid: 999_999,
            bytes: 33 * GIB,
            label: "crashed-model".to_owned(),
            shared_key: None,
            created_at_unix_s: 1,
        };
        std::fs::write(
            &stale_path,
            serde_json::to_vec(&stale_rec).expect("serialize"),
        )
        .expect("write stale");

        // Plant an actively locked peer file simulating a live second process holding a shared
        // arena.
        let peer_path = tmp.path().join("888888-1.res.lock");
        let mut peer_file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(true)
            .open(&peer_path)
            .expect("open peer");
        peer_file.try_lock().expect("lock peer");
        let peer_rec = ReservationRecord {
            pid: 888_888,
            bytes: 10 * GIB,
            label: "peer-shared".to_owned(),
            shared_key: Some("qwen4_q4_v1".to_owned()),
            created_at_unix_s: 2,
        };
        peer_file
            .write_all(&serde_json::to_vec(&peer_rec).expect("serialize"))
            .expect("write peer");
        peer_file.flush().expect("flush peer");

        // Inspecting peers cleans the stale unlocked file and reports the live locked peer.
        let summary = guard.inspect_peers();
        assert!(!stale_path.exists(), "stale lock file must be pruned");
        assert_eq!(summary.active_peer_count, 1);
        assert_eq!(summary.total_peer_reserved_bytes, 10 * GIB);
        assert!(summary.active_shared_keys.contains("qwen4_q4_v1"));

        // With 22 GiB avail (~14.3 GiB safe) - 10 GiB peer = ~4.3 GiB left:
        // - Loading a NEW 10 GiB unshared model must fail.
        // - Mapping the SAME `qwen4_q4_v1` 10 GiB shared arena charges 0 incremental bytes ->
        //   succeeds!
        let tel = sample_64g_telemetry(22, 6);
        assert!(
            guard
                .reserve(Some(&tel), 10 * GIB, "new-unshared", None)
                .is_err()
        );
        let shared_res = guard
            .reserve(Some(&tel), 10 * GIB, "peer-shared", Some("qwen4_q4_v1"))
            .expect("shared arena mapping should succeed with 0 incremental bytes")
            .expect("reservation created");
        assert_eq!(shared_res.reserved_bytes(), 0);
        drop(shared_res);
        drop(peer_file);
    }
}

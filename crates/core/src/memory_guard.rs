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

/// Snapshot of XNU `vm_statistics64` (rev 1) byte counters and `kern.memorystatus_level` used to
/// estimate available unified/system memory on macOS (`clade:RFC-169`, `clade:DES-577`).
///
/// Kept pure and `#![forbid(unsafe_code)]` inside `tensa-core` so `tensa-metal` and `tensa-cpu`
/// share identical accounting logic and every edge case is unit-tested on all CI platforms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MacosVmCounters {
    /// Total physical RAM (`hw.memsize`).
    pub total_bytes: u64,
    /// Immediately free / zeroed pages (`free_count * page_size`).
    pub free_bytes: u64,
    /// Active pageable pages (`active_count * page_size`).
    pub active_bytes: u64,
    /// Inactive pageable pages (`inactive_count * page_size`).
    pub inactive_bytes: u64,
    /// Non-pageable wired pages (`wire_count * page_size`).
    pub wired_bytes: u64,
    /// Volatile purgeable pages (`purgeable_count * page_size`; subset of `internal_bytes`).
    pub purgeable_bytes: u64,
    /// Clean file-backed pages (`external_page_count * page_size`; includes `speculative_count`).
    pub external_bytes: u64,
    /// Anonymous internal pages (`internal_page_count * page_size`; includes `purgeable_bytes`).
    pub internal_bytes: u64,
    /// Physical RAM occupied by XNU's VM compressor (`compressor_page_count * page_size`).
    pub compressor_bytes: u64,
    /// Original logical bytes stored in XNU's VM compressor
    /// (`total_uncompressed_pages_in_compressor * page_size`).
    pub compressor_uncompressed_bytes: u64,
    /// Optional XNU `kern.memorystatus_level` system-wide free percentage (`0..=100`).
    pub memorystatus_level_pct: Option<u32>,
    /// Live OS memory pressure tier (`kern.memorystatus_vm_pressure_level`).
    pub pressure: MemoryPressure,
}

impl MacosVmCounters {
    /// Estimates physical memory bytes available without heavy swap thrashing on macOS.
    ///
    /// Accounts for three XNU virtual-memory properties:
    /// 1. **Activity Monitor purgeable identity**: `purgeable_bytes` is a volatile subset of
    ///    `internal_bytes`, so non-purgeable app memory is `internal_bytes - purgeable_bytes`.
    /// 2. **Immediate reclaimable base**: `min(total - (wired + app + compressor), free + purgeable
    ///    + external)` covers zeroed pages, volatile purgeable memory, and clean file-backed caches
    ///    (which already include `speculative_count` in XNU).
    /// 3. **Bounded in-RAM VM compressor headroom (`pressure == Normal` only)**: on long-uptime
    ///    macOS workstations, XNU leaves cold inactive anonymous pages uncompressed until RAM is
    ///    demanded. Using the live observed compressor ratio (`uncompressed / compressed`, clamped
    ///    to `[1.0x, 2.5x]`, default `2.0x` on a fresh boot with an empty compressor) and capping
    ///    compressed pool growth at `35%` of `total_bytes`, credits only the net physical RAM
    ///    reclaimed by compressing estimated inactive non-purgeable app pages—never active app
    ///    memory, never incompressible workloads (`ratio <= 1.0`), and `0` whenever `pressure >=
    ///    Warning`.
    ///
    /// The result is strictly bounded above by `total - wired - compressor` and (for the
    /// compressor bonus) by XNU's `kern.memorystatus_level` free-memory ceiling.
    #[must_use]
    pub fn estimate_available_bytes(&self) -> u64 {
        if self.total_bytes == 0 {
            return 0;
        }

        // 1. Activity Monitor identity: volatile `purgeable` pages are counted inside `internal`.
        let app_bytes = self.internal_bytes.saturating_sub(self.purgeable_bytes);
        let used_immediate = self
            .wired_bytes
            .saturating_add(app_bytes)
            .saturating_add(self.compressor_bytes);
        let immediate_by_subtraction = self.total_bytes.saturating_sub(used_immediate);
        let immediate_by_reclaimable = self
            .free_bytes
            .saturating_add(self.purgeable_bytes)
            .saturating_add(self.external_bytes);
        let immediate_avail = immediate_by_subtraction.min(immediate_by_reclaimable);

        // 2. Under Warning/Critical pressure, credit zero additional compressor reclaim.
        if self.pressure >= MemoryPressure::Warning {
            return immediate_avail;
        }

        // 3. Estimate inactive non-purgeable anonymous bytes (`inactive_app`). In XNU: `internal +
        //    external == active + inactive + speculative`. The proportional split avoids
        //    double-counting inactive file-backed pages already in `external_bytes`, while the
        //    pigeonhole bound guarantees we never undercount when `inactive > external +
        //    purgeable`.
        let pageable_bytes = self.internal_bytes.saturating_add(self.external_bytes);
        let clamped_inactive = self.inactive_bytes.min(pageable_bytes);
        let proportional_inactive_app = if pageable_bytes > 0 {
            let num = u128::from(clamped_inactive) * u128::from(app_bytes);
            let q = num / u128::from(pageable_bytes);
            u64::try_from(q).unwrap_or(u64::MAX).min(app_bytes)
        } else {
            0
        };
        let pigeonhole_inactive_app = clamped_inactive
            .saturating_sub(self.external_bytes)
            .saturating_sub(self.purgeable_bytes)
            .min(app_bytes);
        let inactive_app_bytes = proportional_inactive_app.max(pigeonhole_inactive_app);

        // 4. Live VM compressor physical retention fraction `keep_num / keep_den = c / u`:
        //    - Live ratio <= 1.0x (incompressible data) -> `1000 / 1000` (0% reclaimed).
        //    - Live ratio > 1.0x -> clamped to `[400/1000, 1000/1000]` (at most 2.5x = 60% net).
        //    - Empty compressor (fresh boot) -> conservative `500 / 1000` (2.0x = 50% net).
        let (keep_num, keep_den): (u128, u128) = if self.compressor_bytes > 0 {
            if self.compressor_uncompressed_bytes <= self.compressor_bytes {
                (1000, 1000)
            } else {
                let c_permille = ((u128::from(self.compressor_bytes) * 1000)
                    / u128::from(self.compressor_uncompressed_bytes))
                .clamp(400, 1000);
                (c_permille, 1000)
            }
        } else {
            (500, 1000)
        };

        let reclaim_num = keep_den.saturating_sub(keep_num);
        let compressible_reclaimable = if inactive_app_bytes == 0 || reclaim_num == 0 {
            0
        } else {
            // Keep compressed pool <= 35% of physical RAM to avoid swap thrashing.
            let compressor_budget = (u128::from(self.total_bytes) * 35) / 100;
            let compressor_headroom =
                compressor_budget.saturating_sub(u128::from(self.compressor_bytes));
            if compressor_headroom == 0 {
                0
            } else {
                // Compressing `x` bytes consumes `x * keep_num / keep_den <= compressor_headroom`.
                let max_x_by_pool = (compressor_headroom * keep_den) / keep_num;
                let x = u128::from(inactive_app_bytes).min(max_x_by_pool);
                u64::try_from((x * reclaim_num) / keep_den).unwrap_or(u64::MAX)
            }
        };

        let mut available = immediate_avail.saturating_add(compressible_reclaimable);

        // 5. Never let the compressor bonus exceed XNU's `kern.memorystatus_level` free ceiling
        //    (while keeping proven `immediate_avail` intact).
        if let Some(level_pct) = self.memorystatus_level_pct {
            let clamped_pct = u128::from(level_pct.min(100));
            let kernel_ceiling = u64::try_from((u128::from(self.total_bytes) * clamped_pct) / 100)
                .unwrap_or(u64::MAX);
            available = available.min(kernel_ceiling.max(immediate_avail));
        }

        // 6. Hard physical invariant: cannot exceed `total - wired - compressor`.
        let physical_ceiling = self
            .total_bytes
            .saturating_sub(self.wired_bytes)
            .saturating_sub(self.compressor_bytes);
        available.min(physical_ceiling)
    }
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

    /// Computes bytes permanently reserved for the OS, WindowServer, and kernel subsystems.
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
        let os_reserve = self.os_reserve_bytes(telemetry.total_bytes);
        let avail_after_reserve = telemetry.available_bytes.saturating_sub(os_reserve);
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

    #[test]
    fn test_macos_vm_counters_subtracts_purgeable_from_internal_app_memory() {
        // Activity Monitor identity: `purgeable` is a volatile subset of `internal`.
        // `total=40 GiB`, `wired=6`, `compressor=2`, `internal=20` (incl. `purgeable=4`),
        // `external=10`, `free=2`, `inactive=0` -> exact immediate available = `16 GiB`.
        let c = MacosVmCounters {
            total_bytes: 40 * GIB,
            free_bytes: 2 * GIB,
            active_bytes: 30 * GIB,
            inactive_bytes: 0,
            wired_bytes: 6 * GIB,
            purgeable_bytes: 4 * GIB,
            external_bytes: 10 * GIB,
            internal_bytes: 20 * GIB,
            compressor_bytes: 2 * GIB,
            compressor_uncompressed_bytes: 4 * GIB,
            memorystatus_level_pct: Some(70),
            pressure: MemoryPressure::Normal,
        };
        assert_eq!(c.estimate_available_bytes(), 16 * GIB);
    }

    #[test]
    fn test_macos_vm_counters_credits_bounded_inactive_compressor_reclaim_on_workstation() {
        // Real 64 GiB M2 Max workstation capture (75% system-wide free, normal pressure):
        // immediate = 27.17 GiB (free 12.24 + ext 14.00 + purgeable 0.93),
        // inactive = 19.41 GiB, internal = 21.51 GiB, compressor = 10.65 GiB (1.81x ratio).
        let c = MacosVmCounters {
            total_bytes: 64 * GIB,
            free_bytes: 12_538 * MIB,
            active_bytes: 16_406 * MIB,
            inactive_bytes: 19_877 * MIB,
            wired_bytes: 4_865 * MIB,
            purgeable_bytes: 956 * MIB,
            external_bytes: 14_340 * MIB,
            internal_bytes: 22_026 * MIB,
            compressor_bytes: 10_907 * MIB,
            compressor_uncompressed_bytes: 19_768 * MIB,
            memorystatus_level_pct: Some(75),
            pressure: MemoryPressure::Normal,
        };
        let avail = c.estimate_available_bytes();
        // ~27.18 GiB immediate + ~5.05 GiB compressor reclaim = ~32.2 GiB available,
        // leaving ~24.5 GiB safe available after the 7.68 GiB OS reserve (fits 20.85 GiB Qwen4).
        assert!(
            avail > 31 * GIB && avail < 34 * GIB,
            "expected ~32.2 GiB available, got {}",
            format_gib(avail)
        );
        let tel = MemoryTelemetry {
            total_bytes: c.total_bytes,
            available_bytes: avail,
            wired_bytes: c.wired_bytes,
            wired_limit_bytes: 48 * GIB,
            device_allocated_bytes: 0,
            recommended_working_set_bytes: 48 * GIB,
            pressure: c.pressure,
            unified_memory: true,
        };
        let policy = MemoryPolicy::default();
        assert!(
            policy
                .check_alloc(&tel, 21 * GIB, 0, "qwen4-ple-disk")
                .is_ok(),
            "21 GiB model should fit cleanly when host reports 75% free and 32+ GiB available"
        );
        assert!(
            policy
                .check_alloc(&tel, 35 * GIB, 0, "oversized-model")
                .is_err(),
            "35 GiB model must still be rejected safely"
        );
    }

    #[test]
    fn test_macos_vm_counters_protects_against_active_llm_incompressible_and_pressure() {
        // 1. Active 25 GiB LLM running in another process (`active=28`, `inactive=7`): active
        //    anonymous pages are NOT credited -> safe available stays tiny (~3 GiB).
        let active_llm = MacosVmCounters {
            total_bytes: 64 * GIB,
            free_bytes: 2 * GIB,
            active_bytes: 28 * GIB,
            inactive_bytes: 7 * GIB,
            wired_bytes: 5 * GIB,
            purgeable_bytes: GIB,
            external_bytes: 5 * GIB,
            internal_bytes: 30 * GIB,
            compressor_bytes: 2 * GIB,
            compressor_uncompressed_bytes: 4 * GIB,
            memorystatus_level_pct: Some(50),
            pressure: MemoryPressure::Normal,
        };
        let avail_active = active_llm.estimate_available_bytes();
        assert!(
            avail_active < 12 * GIB,
            "must not over-report when active LLM occupies RAM: {}",
            format_gib(avail_active)
        );

        // 2. Incompressible workload (`uncompressed <= compressed`, ratio <= 1.0x): 0 credit.
        let incompressible = MacosVmCounters {
            total_bytes: 64 * GIB,
            free_bytes: 2 * GIB,
            active_bytes: 10 * GIB,
            inactive_bytes: 25 * GIB,
            wired_bytes: 5 * GIB,
            purgeable_bytes: 0,
            external_bytes: 5 * GIB,
            internal_bytes: 30 * GIB,
            compressor_bytes: 10 * GIB,
            compressor_uncompressed_bytes: 10 * GIB,
            memorystatus_level_pct: Some(60),
            pressure: MemoryPressure::Normal,
        };
        assert_eq!(incompressible.estimate_available_bytes(), 7 * GIB);

        // 3. Bloated compressor (>= 35% of total RAM): 0 additional compressor credit.
        let bloated_comp = MacosVmCounters {
            compressor_bytes: 24 * GIB,
            compressor_uncompressed_bytes: 48 * GIB,
            internal_bytes: 20 * GIB,
            inactive_bytes: 15 * GIB,
            ..incompressible
        };
        assert_eq!(bloated_comp.estimate_available_bytes(), 7 * GIB);

        // 4. Warning / Critical pressure: 0 additional compressor credit.
        let warned = MacosVmCounters {
            compressor_bytes: 4 * GIB,
            compressor_uncompressed_bytes: 8 * GIB,
            pressure: MemoryPressure::Warning,
            ..incompressible
        };
        assert_eq!(warned.estimate_available_bytes(), 7 * GIB);

        // 5. Low `kern.memorystatus_level` caps compressor bonus cleanly.
        let low_level = MacosVmCounters {
            compressor_bytes: 4 * GIB,
            compressor_uncompressed_bytes: 8 * GIB,
            memorystatus_level_pct: Some(15), // 9.6 GiB ceiling on 64 GiB
            ..incompressible
        };
        assert!(low_level.estimate_available_bytes() <= (64 * GIB * 15) / 100);
        assert!(low_level.estimate_available_bytes() >= 7 * GIB);
    }

    #[test]
    fn test_macos_vm_counters_handles_fresh_boot_and_zero_edges() {
        assert_eq!(MacosVmCounters::default().estimate_available_bytes(), 0);

        // Fresh boot (`compressor_bytes == 0`): uses conservative 2.0x (50%) net reclaim.
        let fresh = MacosVmCounters {
            total_bytes: 32 * GIB,
            free_bytes: 10 * GIB,
            active_bytes: 6 * GIB,
            inactive_bytes: 8 * GIB,
            wired_bytes: 4 * GIB,
            purgeable_bytes: GIB,
            external_bytes: 4 * GIB,
            internal_bytes: 10 * GIB,
            compressor_bytes: 0,
            compressor_uncompressed_bytes: 0,
            memorystatus_level_pct: Some(85),
            pressure: MemoryPressure::Normal,
        };
        // immediate = 15 GiB; app = 9 GiB; pageable = 14 GiB; inactive_app = 8 * 9 / 14 ~= 5.14
        // GiB; 50% net reclaim ~= 2.57 GiB -> ~17.57 GiB.
        let avail = fresh.estimate_available_bytes();
        assert!(avail > 17 * GIB && avail < 18 * GIB, "avail={avail}");
    }
}

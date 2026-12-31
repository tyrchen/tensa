//! Pure, `#![forbid(unsafe_code)]` macOS XNU virtual-memory availability estimation
//! (`clade:RFC-169`, `clade:DES-577`).
//!
//! Translates raw XNU `host_statistics64(HOST_VM_INFO64)` rev-2 counters and
//! `kern.memorystatus_level` / `kern.memorystatus_vm_pressure_level` into a conservative estimate
//! of physical RAM available without heavy swap thrashing. Keeping this arithmetic inside
//! `tensa-core` ensures `tensa-metal` and `tensa-cpu` share identical accounting logic and allows
//! exhaustive unit and property-based testing on every CI platform.
#![forbid(unsafe_code)]

use crate::memory_guard::MemoryPressure;

/// Snapshot of XNU `vm_statistics64` (rev 2) byte counters and `kern.memorystatus_level` used to
/// estimate available unified/system memory on macOS (`clade:RFC-169`, `clade:DES-577`).
///
/// Field conventions match raw `host_statistics64(HOST_VM_INFO64)` semantics so backend callers
/// can populate each field directly by multiplying page counts by `hw.pagesize`:
/// - `free_bytes` **includes** `speculative_bytes` (XNU sets `free_count = vm_page_free_count +
///   speculative_count`).
/// - `external_bytes` **includes** `speculative_bytes`.
/// - `internal_bytes` **includes** `purgeable_bytes`.
/// - `compressor_uncompressed_bytes` (`c_segment_pages_compressed`) **includes**
///   `compressor_swapped_bytes` (`vm_page_swapped_count`), whereas `compressor_bytes`
///   (`VM_PAGE_COMPRESSOR_COUNT`) counts only physical RAM pages currently occupied by in-RAM
///   compressor segments.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MacosVmCounters {
    /// Total physical RAM (`hw.memsize`).
    pub total_bytes: u64,
    /// Raw free pages from `vm_statistics64` (`free_count * page_size`; includes
    /// `speculative_bytes`).
    pub free_bytes: u64,
    /// Speculative read-ahead pages (`speculative_count * page_size`; subset of both
    /// `free_bytes` and `external_bytes`).
    pub speculative_bytes: u64,
    /// Active pageable pages (`active_count * page_size`).
    pub active_bytes: u64,
    /// Inactive pageable pages (`inactive_count * page_size`).
    pub inactive_bytes: u64,
    /// Non-pageable wired pages (`wire_count * page_size`).
    pub wired_bytes: u64,
    /// Volatile purgeable pages (`purgeable_count * page_size`; subset of `internal_bytes`).
    pub purgeable_bytes: u64,
    /// Clean file-backed pages (`external_page_count * page_size`; includes `speculative_bytes`).
    pub external_bytes: u64,
    /// Anonymous internal pages (`internal_page_count * page_size`; includes `purgeable_bytes`).
    pub internal_bytes: u64,
    /// Physical RAM occupied by in-RAM XNU VM compressor segments
    /// (`compressor_page_count * page_size`).
    pub compressor_bytes: u64,
    /// Total logical uncompressed bytes stored in the XNU VM compressor, including swapped-out
    /// segments (`total_uncompressed_pages_in_compressor * page_size`).
    pub compressor_uncompressed_bytes: u64,
    /// Logical uncompressed bytes currently swapped out to disk by the VM compressor
    /// (`swapped_count * page_size`; subset of `compressor_uncompressed_bytes`).
    pub compressor_swapped_bytes: u64,
    /// Optional XNU `kern.memorystatus_level` system-wide free percentage (`0..=100`).
    pub memorystatus_level_pct: Option<u32>,
    /// Live OS memory pressure tier (`kern.memorystatus_vm_pressure_level`).
    pub pressure: MemoryPressure,
}

impl MacosVmCounters {
    /// Creates a zeroed counter snapshot for a host with `total_bytes` of physical RAM.
    #[must_use]
    pub const fn new(total_bytes: u64) -> Self {
        Self {
            total_bytes,
            free_bytes: 0,
            speculative_bytes: 0,
            active_bytes: 0,
            inactive_bytes: 0,
            wired_bytes: 0,
            purgeable_bytes: 0,
            external_bytes: 0,
            internal_bytes: 0,
            compressor_bytes: 0,
            compressor_uncompressed_bytes: 0,
            compressor_swapped_bytes: 0,
            memorystatus_level_pct: None,
            pressure: MemoryPressure::Normal,
        }
    }

    /// Computes immediately reclaimable physical memory without compressing any anonymous pages.
    ///
    /// Applies two exact XNU identities:
    /// 1. **Activity Monitor purgeable identity**: `app = internal - purgeable`.
    /// 2. **Speculative deduplication**: `truly_free = free - speculative` so speculative pages
    ///    (which XNU counts in both `free_count` and `external_page_count`) are counted exactly
    ///    once in `truly_free + purgeable + external`.
    #[must_use]
    pub const fn immediate_available_bytes(&self) -> u64 {
        if self.total_bytes == 0 {
            return 0;
        }
        let app_bytes = self.internal_bytes.saturating_sub(self.purgeable_bytes);
        let used_immediate = self
            .wired_bytes
            .saturating_add(app_bytes)
            .saturating_add(self.compressor_bytes);
        let immediate_by_subtraction = self.total_bytes.saturating_sub(used_immediate);

        let truly_free_bytes = self.free_bytes.saturating_sub(self.speculative_bytes);
        let immediate_by_reclaimable = truly_free_bytes
            .saturating_add(self.purgeable_bytes)
            .saturating_add(self.external_bytes);

        if immediate_by_subtraction < immediate_by_reclaimable {
            immediate_by_subtraction
        } else {
            immediate_by_reclaimable
        }
    }

    /// Estimates physical memory bytes available without heavy swap thrashing on macOS.
    ///
    /// Combines [`Self::immediate_available_bytes`] with a strictly bounded in-RAM VM compressor
    /// reclaim credit (`pressure == MemoryPressure::Normal` only):
    /// 1. **Dual-pigeonhole inactive app lower bound**: In XNU, `active + inactive + speculative ==
    ///    internal + external`. Even in the worst case where 100% of non-speculative file caches
    ///    and purgeable pages are inactive (or 100% of active pages belong to anonymous apps), at
    ///    least `min(inactive - (external - speculative) - purgeable, app - active)` bytes of
    ///    non-purgeable app memory are provably cold/inactive. This never credits active anonymous
    ///    memory (e.g. a concurrent LLM process) even when large file caches sit in the inactive
    ///    queue.
    /// 2. **Swap-adjusted in-RAM compressor ratio**: Subtracts `compressor_swapped_bytes` from
    ///    `compressor_uncompressed_bytes` before dividing by `compressor_bytes` so swapped-out
    ///    segments cannot inflate the apparent in-RAM compression ratio. Clamped to `[1.0x, 2.5x]`
    ///    (at most 60% net reclaim; conservative `2.0x` default only on a clean fresh boot with
    ///    zero compressor and zero swap activity; `0%` whenever in-RAM ratio `<= 1.0x`).
    /// 3. **Bounded compressor pool growth**: Caps compressed pool growth at `35%` of `total_bytes`
    ///    to avoid swap thrashing.
    /// 4. **Ceilings**: Bounds any compressor bonus by `kern.memorystatus_level` (preserving proven
    ///    `immediate_available_bytes`) and enforces the hard physical ceiling `total - wired -
    ///    compressor`.
    #[must_use]
    pub fn estimate_available_bytes(&self) -> u64 {
        if self.total_bytes == 0 {
            return 0;
        }

        let immediate_avail = self.immediate_available_bytes();

        // Under Warning/Critical pressure, credit zero additional compressor reclaim.
        if self.pressure >= MemoryPressure::Warning {
            return immediate_avail;
        }

        // Dual-pigeonhole lower bound on inactive non-purgeable anonymous app memory:
        //   1) `inactive - (external - speculative) - purgeable` (worst case: all non-speculative
        //      file-backed and purgeable pages are inactive)
        //   2) `app - active` (worst case: all active pages are non-purgeable anonymous app pages)
        // When XNU counters satisfy `active + inactive + speculative == internal + external`,
        // both expressions are algebraically identical; taking `.min()` protects against
        // transient counter skew and guarantees active anonymous memory is never credited.
        let app_bytes = self.internal_bytes.saturating_sub(self.purgeable_bytes);
        let non_spec_external = self.external_bytes.saturating_sub(self.speculative_bytes);
        let from_inactive_queue = self
            .inactive_bytes
            .saturating_sub(non_spec_external)
            .saturating_sub(self.purgeable_bytes);
        let from_active_ceiling = app_bytes.saturating_sub(self.active_bytes);
        let inactive_app_bytes = from_inactive_queue.min(from_active_ceiling).min(app_bytes);

        // Live in-RAM VM compressor physical retention fraction `keep_num / keep_den = c / u_ram`:
        // - Subtract `compressor_swapped_bytes` from `compressor_uncompressed_bytes` so segments
        //   already paged out to SSD cannot artificially inflate the in-RAM compression ratio.
        // - Live in-RAM ratio <= 1.0x (incompressible or sparse/fragmented pool) -> 0% reclaimed.
        // - Live in-RAM ratio > 1.0x -> clamped to `[400/1000, 1000/1000]` (at most 2.5x = 60%).
        // - Clean fresh boot (zero compressor RAM, zero uncompressed, zero swap) -> conservative
        //   `500/1000` (2.0x = 50% net).
        let in_ram_uncompressed = self
            .compressor_uncompressed_bytes
            .saturating_sub(self.compressor_swapped_bytes);
        let (keep_num, keep_den): (u128, u128) = if self.compressor_bytes > 0 {
            if in_ram_uncompressed <= self.compressor_bytes {
                (1000, 1000)
            } else {
                let c_permille = ((u128::from(self.compressor_bytes) * 1000)
                    / u128::from(in_ram_uncompressed))
                .clamp(400, 1000);
                (c_permille, 1000)
            }
        } else if self.compressor_uncompressed_bytes == 0 && self.compressor_swapped_bytes == 0 {
            (500, 1000)
        } else {
            // Compressor RAM is empty while swap/compressor activity already occurred: stay
            // conservative rather than assuming a fresh-boot 2.0x ratio.
            (1000, 1000)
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

        // Secondary ceiling from XNU's `kern.memorystatus_level` (while keeping proven
        // `immediate_avail` intact).
        if let Some(level_pct) = self.memorystatus_level_pct {
            let clamped_pct = u128::from(level_pct.min(100));
            let kernel_ceiling = u64::try_from((u128::from(self.total_bytes) * clamped_pct) / 100)
                .unwrap_or(u64::MAX);
            available = available.min(kernel_ceiling.max(immediate_avail));
        }

        // Hard physical invariant: cannot exceed `total - wired - compressor`.
        let physical_ceiling = self
            .total_bytes
            .saturating_sub(self.wired_bytes)
            .saturating_sub(self.compressor_bytes);
        available.min(physical_ceiling)
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use proptest::prelude::*;

    use super::*;
    use crate::memory_guard::{MemoryPolicy, MemoryTelemetry, format_gib};

    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * MIB;
    const PAGE_16K: u64 = 16_384;

    /// Helper for consistent XNU page partitions where:
    /// - `free_bytes = truly_free + speculative`
    /// - `external_bytes = non_spec_external + speculative`
    /// - `active + inactive == internal + non_spec_external`
    #[allow(clippy::too_many_arguments)]
    fn partition_counters(
        total_gib: u64,
        truly_free_gib: u64,
        speculative_gib: u64,
        active_gib: u64,
        inactive_gib: u64,
        wired_gib: u64,
        purgeable_gib: u64,
        non_spec_external_gib: u64,
        internal_gib: u64,
        compressor_gib: u64,
        uncompressed_gib: u64,
        swapped_gib: u64,
    ) -> MacosVmCounters {
        let mut c = MacosVmCounters::new(total_gib * GIB);
        c.free_bytes = (truly_free_gib + speculative_gib) * GIB;
        c.speculative_bytes = speculative_gib * GIB;
        c.active_bytes = active_gib * GIB;
        c.inactive_bytes = inactive_gib * GIB;
        c.wired_bytes = wired_gib * GIB;
        c.purgeable_bytes = purgeable_gib * GIB;
        c.external_bytes = (non_spec_external_gib + speculative_gib) * GIB;
        c.internal_bytes = internal_gib * GIB;
        c.compressor_bytes = compressor_gib * GIB;
        c.compressor_uncompressed_bytes = uncompressed_gib * GIB;
        c.compressor_swapped_bytes = swapped_gib * GIB;
        c.pressure = MemoryPressure::Normal;
        c
    }

    #[test]
    fn test_subtracts_purgeable_from_internal_app_memory() {
        // Activity Monitor identity: `purgeable` is a volatile subset of `internal`.
        // `total=40 GiB`, `wired=6`, `compressor=2`, `internal=20` (incl. `purgeable=4`),
        // `external=10`, `free=2`, `inactive=0` -> exact immediate available = `16 GiB`.
        let mut c = partition_counters(40, 2, 0, 30, 0, 6, 4, 10, 20, 2, 4, 0);
        c.memorystatus_level_pct = Some(70);
        assert_eq!(c.immediate_available_bytes(), 16 * GIB);
        assert_eq!(c.estimate_available_bytes(), 16 * GIB);
    }

    #[test]
    fn test_speculative_pages_are_not_double_counted_with_free_and_external() {
        // On Apple Silicon, `total_bytes` exceeds accounted VM pages by kernel-stolen/tag-storage
        // RAM (~1 GiB), so `immediate_by_subtraction` has slack. When XNU holds 3 GiB of
        // speculative read-ahead pages (counted in BOTH `free_count` and `external_page_count`),
        // `truly_free = free - speculative` ensures speculative pages are counted exactly once.
        //
        // Accounted RAM = truly_free(4) + active(20) + inactive(15) + speculative(3) + wired(6)
        // + compressor(14) = 62 GiB out of 64 GiB (2 GiB kernel-stolen slack).
        // external = non_spec(12) + speculative(3) = 15 GiB; internal = 23 GiB (purgeable = 1).
        // True immediate reclaimable = truly_free(4) + external(15) + purgeable(1) = 20 GiB
        // (NOT 23 GiB from double-counting `speculative=3`!).
        let c = partition_counters(64, 4, 3, 20, 15, 6, 1, 12, 23, 14, 14, 0);
        assert_eq!(c.immediate_available_bytes(), 20 * GIB);
        assert_eq!(c.estimate_available_bytes(), 20 * GIB);
    }

    #[test]
    fn test_m2_max_64gib_workstation_capture_admits_21gib_and_rejects_35gib() {
        // Real 64 GiB M2 Max workstation capture (75% system-wide free, normal pressure):
        // immediate = 27.18 GiB (free 12,538 + ext 14,340 + purgeable 956 MiB),
        // guaranteed inactive_app = min(19,877 - 14,340 - 956, 21,070 - 16,406) = 4,581 MiB,
        // live compressor = 10,907 MiB holding 19,768 MiB uncompressed (1.81x, 44.9% net reclaim).
        let mut c = MacosVmCounters::new(64 * GIB);
        c.free_bytes = 12_538 * MIB;
        c.active_bytes = 16_406 * MIB;
        c.inactive_bytes = 19_877 * MIB;
        c.wired_bytes = 4_865 * MIB;
        c.purgeable_bytes = 956 * MIB;
        c.external_bytes = 14_340 * MIB;
        c.internal_bytes = 22_026 * MIB;
        c.compressor_bytes = 10_907 * MIB;
        c.compressor_uncompressed_bytes = 19_768 * MIB;
        c.memorystatus_level_pct = Some(75);
        c.pressure = MemoryPressure::Normal;

        let immediate = c.immediate_available_bytes();
        let avail = c.estimate_available_bytes();
        // ~27.18 GiB immediate + ~2.01 GiB proven inactive-app compressor reclaim = ~29.19 GiB,
        // leaving ~21.51 GiB safe available after the 7.68 GiB OS reserve (fits 20.85 GiB Qwen4).
        assert_eq!(immediate, (12_538 + 956 + 14_340) * MIB);
        assert!(
            avail > 29 * GIB && avail < 30 * GIB,
            "expected ~29.19 GiB available, got {}",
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
            "21 GiB model should fit cleanly when safe available is ~21.5 GiB"
        );
        assert!(
            policy
                .check_alloc(&tel, 35 * GIB, 0, "oversized-model")
                .is_err(),
            "35 GiB model must still be rejected safely"
        );
    }

    #[test]
    fn test_swapped_pages_are_subtracted_from_in_ram_compressor_ratio() {
        // 1. Live 64 GiB Apple Silicon `host_statistics64` rev-2 capture with active swap:
        //    `compressor = 42,863` pages, `uncompressed = 116,982`, `swapped = 81,616`. Without
        //    subtracting `swapped`, `116,982 / 42,863 = 2.73x` would falsely clamp to 2.5x! After
        //    subtracting `swapped`, `in_ram_uncompressed = 35,366 <= 42,863` -> 0% bonus.
        let mut live = MacosVmCounters::new(64 * GIB);
        live.free_bytes = 928_910 * PAGE_16K;
        live.speculative_bytes = 22_265 * PAGE_16K;
        live.active_bytes = 1_451_517 * PAGE_16K;
        live.inactive_bytes = 1_431_000 * PAGE_16K;
        live.wired_bytes = 279_695 * PAGE_16K;
        live.purgeable_bytes = 4_078 * PAGE_16K;
        live.external_bytes = 657_949 * PAGE_16K;
        live.internal_bytes = 2_246_833 * PAGE_16K;
        live.compressor_bytes = 42_863 * PAGE_16K;
        live.compressor_uncompressed_bytes = 116_982 * PAGE_16K;
        live.compressor_swapped_bytes = 81_616 * PAGE_16K;
        live.memorystatus_level_pct = Some(92);
        live.pressure = MemoryPressure::Normal;

        let expected_immediate = (928_910 - 22_265 + 4_078 + 657_949) * PAGE_16K;
        assert_eq!(live.immediate_available_bytes(), expected_immediate);
        assert_eq!(live.estimate_available_bytes(), expected_immediate);

        // 2. Adversarial 1.0x incompressible workload where 6 GiB swapped out and 4 GiB remain in
        //    RAM (`uncompressed=10`, `swapped=6`, `compressor=4`): true in-RAM ratio is 1.0x ->
        //    must grant ZERO compressor credit (never fooled into 10/4 = 2.5x!).
        let swapped_incompressible = partition_counters(64, 2, 0, 10, 25, 5, 0, 5, 30, 4, 10, 6);
        assert_eq!(swapped_incompressible.estimate_available_bytes(), 7 * GIB);

        // 3. All compressed segments swapped out (`compressor=0`, `swapped=4`, `uncompressed=4`):
        //    NOT a clean fresh boot -> must stay conservative with 0 bonus.
        let all_swapped = partition_counters(64, 2, 0, 10, 25, 5, 0, 5, 30, 0, 4, 4);
        assert_eq!(all_swapped.estimate_available_bytes(), 7 * GIB);

        // 4. Valid mixed state: 6 GiB swapped out + 8 GiB uncompressed in 4 GiB in-RAM compressor
        //    (`uncompressed=14`, `swapped=6`, `compressor=4` -> true in-RAM ratio = 2.0x = 50% net,
        //    NOT 14/4 = 3.5x -> clamped 60%). `inactive_app = min(25 - 5, 30 - 10) = 20 GiB`; 50%
        //    net = +10 GiB (pool grows 4 -> 14 GiB <= 22.4 GiB 35% cap) -> 7 + 10 = 17 GiB exact.
        let mixed = partition_counters(64, 2, 0, 10, 25, 5, 0, 5, 30, 4, 14, 6);
        assert_eq!(mixed.estimate_available_bytes(), 17 * GIB);
    }

    #[test]
    fn test_active_llm_plus_large_inactive_file_cache_grants_zero_compressor_credit() {
        // Adversarial regression: another process holds a 25 GiB ACTIVE anonymous LLM
        // (`active=25`, `internal=25`, `purgeable=0`) while 20 GiB of sequential file cache sits
        // in the INACTIVE queue (`inactive=20`, `external=20`), `wired=10`, `compressor=5` (2.5x),
        // `free=4`. True inactive app memory is 0 -> must report exact 24 GiB with ZERO credit
        // stolen from the active LLM.
        let active_llm_with_cache = partition_counters(64, 4, 0, 25, 20, 10, 0, 20, 25, 5, 13, 0);
        assert_eq!(active_llm_with_cache.immediate_available_bytes(), 24 * GIB);
        assert_eq!(active_llm_with_cache.estimate_available_bytes(), 24 * GIB);

        // Active 28 GiB LLM with small 7 GiB inactive queue (`external=5`, `purgeable=1`,
        // `internal=30`, `app=29`): only 1 GiB of app memory is provably inactive -> at 2.0x
        // compressor ratio, at most +0.5 GiB credit on top of 8 GiB immediate = 8.5 GiB.
        let active_llm_small_inactive = partition_counters(64, 2, 0, 28, 7, 5, 1, 5, 30, 2, 4, 0);
        assert_eq!(
            active_llm_small_inactive.estimate_available_bytes(),
            8 * GIB + 512 * MIB
        );

        // Transient counter skew where `inactive > external + purgeable` yet `active >= app`:
        // dual-pigeonhole `.min(app - active)` must still yield 0 compressor credit.
        let mut skewed = active_llm_with_cache;
        skewed.inactive_bytes = 30 * GIB;
        assert_eq!(skewed.estimate_available_bytes(), 24 * GIB);
    }

    #[test]
    fn test_protects_against_bloated_compressor_pressure_caps_and_low_level() {
        let base = partition_counters(64, 2, 0, 10, 25, 5, 0, 5, 30, 10, 10, 0);
        // 1. Incompressible (`in_ram_uncompressed <= compressor`): 0 credit.
        assert_eq!(base.estimate_available_bytes(), 7 * GIB);

        // 2. Bloated compressor (>= 35% of 64 GiB = 22.4 GiB): 0 additional credit.
        let bloated = partition_counters(64, 2, 0, 5, 15, 5, 0, 5, 15, 24, 48, 0);
        assert_eq!(bloated.estimate_available_bytes(), 7 * GIB);

        // 3. Partial compressor pool headroom: total=100 GiB (35% cap = 35 GiB), current
        //    compressor=30 GiB (headroom = 5 GiB) at 2.0x ratio -> can compress at most 10 GiB of
        //    the 40 GiB inactive_app, reclaiming +5 GiB -> 10 + 5 = 15 GiB.
        let capped_pool = partition_counters(100, 5, 0, 5, 45, 10, 0, 5, 45, 30, 60, 0);
        assert_eq!(capped_pool.estimate_available_bytes(), 15 * GIB);

        // 4. Extreme observed ratio (e.g. 10x SV/zero pages) is clamped to max 2.5x (60% net):
        //    `inactive_app = 10 GiB` -> at most +6 GiB reclaim -> 7 + 6 = 13 GiB.
        let clamped_ratio = partition_counters(64, 2, 0, 10, 15, 5, 0, 5, 20, 2, 20, 0);
        assert_eq!(clamped_ratio.estimate_available_bytes(), 13 * GIB);

        // 5. Warning and Critical pressure: strictly 0 compressor bonus.
        for pressure in [MemoryPressure::Warning, MemoryPressure::Critical] {
            let mut pressured = partition_counters(64, 2, 0, 10, 25, 5, 0, 5, 30, 4, 8, 0);
            pressured.pressure = pressure;
            assert_eq!(pressured.estimate_available_bytes(), 7 * GIB);
        }

        // 6. Low `kern.memorystatus_level` caps compressor bonus while keeping immediate intact.
        let mut low_level = partition_counters(64, 2, 0, 10, 25, 5, 0, 5, 30, 4, 8, 0);
        low_level.memorystatus_level_pct = Some(15); // 9.6 GiB ceiling on 64 GiB
        assert_eq!(low_level.estimate_available_bytes(), (64 * GIB * 15) / 100);

        // Even when `memorystatus_level_pct` is below `immediate_avail`, proven immediate is kept.
        low_level.memorystatus_level_pct = Some(5); // 3.2 GiB < 7 GiB immediate
        assert_eq!(low_level.estimate_available_bytes(), 7 * GIB);
    }

    #[test]
    fn test_fresh_boot_zero_and_u64_max_saturation_edges() {
        assert_eq!(MacosVmCounters::default().estimate_available_bytes(), 0);
        assert_eq!(MacosVmCounters::new(0).estimate_available_bytes(), 0);

        // Clean fresh boot (`compressor == 0 && uncompressed == 0 && swapped == 0`): uses
        // conservative 2.0x (50%) net reclaim on exact pigeonhole `inactive_app`.
        // `immediate = 10 + 1 + 4 = 15 GiB`; `app = 9 GiB`; `inactive_app = min(8-4-1, 9-6) = 3`
        // GiB -> 50% net reclaim = +1.5 GiB -> exact 16.5 GiB.
        let mut fresh = partition_counters(32, 10, 0, 6, 8, 4, 1, 4, 10, 0, 0, 0);
        fresh.memorystatus_level_pct = Some(85);
        assert_eq!(fresh.estimate_available_bytes(), 16 * GIB + 512 * MIB);

        // Extreme saturation values must never panic or violate `total - wired - compressor`.
        let mut extreme = MacosVmCounters::new(u64::MAX);
        extreme.free_bytes = u64::MAX;
        extreme.speculative_bytes = 0;
        extreme.inactive_bytes = u64::MAX;
        extreme.external_bytes = u64::MAX;
        extreme.internal_bytes = u64::MAX;
        extreme.wired_bytes = 10 * GIB;
        extreme.compressor_bytes = 5 * GIB;
        extreme.compressor_uncompressed_bytes = u64::MAX;
        extreme.memorystatus_level_pct = Some(u32::MAX);
        let est = extreme.estimate_available_bytes();
        assert!(est <= u64::MAX - 15 * GIB);
    }

    fn arb_pressure() -> impl Strategy<Value = MemoryPressure> {
        prop_oneof![
            Just(MemoryPressure::Normal),
            Just(MemoryPressure::Warning),
            Just(MemoryPressure::Critical),
        ]
    }

    proptest! {
        #[test]
        fn prop_invariants_hold_for_arbitrary_counters(
            total in any::<u64>(),
            free in any::<u64>(),
            speculative in any::<u64>(),
            active in any::<u64>(),
            inactive in any::<u64>(),
            wired in any::<u64>(),
            purgeable in any::<u64>(),
            external in any::<u64>(),
            internal in any::<u64>(),
            compressor in any::<u64>(),
            uncompressed in any::<u64>(),
            swapped in any::<u64>(),
            level in proptest::option::of(0_u32..=150),
            pressure in arb_pressure(),
        ) {
            let mut c = MacosVmCounters::new(total);
            c.free_bytes = free;
            c.speculative_bytes = speculative;
            c.active_bytes = active;
            c.inactive_bytes = inactive;
            c.wired_bytes = wired;
            c.purgeable_bytes = purgeable;
            c.external_bytes = external;
            c.internal_bytes = internal;
            c.compressor_bytes = compressor;
            c.compressor_uncompressed_bytes = uncompressed;
            c.compressor_swapped_bytes = swapped;
            c.memorystatus_level_pct = level;
            c.pressure = pressure;

            let imm = c.immediate_available_bytes();
            let est = c.estimate_available_bytes();
            let physical_ceiling = total.saturating_sub(wired).saturating_sub(compressor);

            prop_assert!(imm <= physical_ceiling);
            prop_assert!(est <= physical_ceiling);
            prop_assert!(est >= imm);

            if pressure >= MemoryPressure::Warning {
                prop_assert_eq!(est, imm);
            }
            if compressor > 0 && uncompressed.saturating_sub(swapped) <= compressor {
                prop_assert_eq!(est, imm);
            }
            let app = internal.saturating_sub(purgeable);
            if app <= active {
                prop_assert_eq!(est, imm);
            }
        }

        #[test]
        fn prop_speculative_never_double_counted_in_valid_xnu_partition(
            truly_free in 0_u64..=(64 * GIB),
            speculative in 0_u64..=(16 * GIB),
            non_spec_ext in 0_u64..=(32 * GIB),
            app in 0_u64..=(64 * GIB),
            purgeable in 0_u64..=(8 * GIB),
            active_frac in 0_u64..=100,
            wired in 0_u64..=(16 * GIB),
            compressor in 0_u64..=(16 * GIB),
            stolen in 0_u64..=(4 * GIB),
        ) {
            let internal = app + purgeable;
            let external = non_spec_ext + speculative;
            let non_spec_pageable = internal + non_spec_ext;
            let active = (non_spec_pageable * active_frac) / 100;
            let inactive = non_spec_pageable - active;
            let total = truly_free + active + inactive + speculative + wired + compressor + stolen;

            let mut c = MacosVmCounters::new(total);
            c.free_bytes = truly_free + speculative;
            c.speculative_bytes = speculative;
            c.active_bytes = active;
            c.inactive_bytes = inactive;
            c.wired_bytes = wired;
            c.purgeable_bytes = purgeable;
            c.external_bytes = external;
            c.internal_bytes = internal;
            c.compressor_bytes = compressor;
            c.compressor_uncompressed_bytes = compressor; // 1.0x -> isolate immediate accounting

            let expected_immediate = truly_free + external + purgeable;
            prop_assert_eq!(c.immediate_available_bytes(), expected_immediate);
            prop_assert_eq!(c.estimate_available_bytes(), expected_immediate);
        }
    }
}

//! Live macOS unified-memory & GPU wired-memory telemetry probe (`clade:RFC-169`,
//! `clade:DES-577`).
//!
//! Queries XNU `host_statistics64(HOST_VM_INFO64)` (rev 2) and `sysctlbyname` (`hw.memsize`,
//! `hw.pagesize`, `kern.memorystatus_vm_pressure_level`, `kern.memorystatus_level`,
//! `iogpu.wired_limit_mb`) with zero external C crate dependencies.

use std::ffi::{CStr, c_char, c_int, c_void};

use objc2::runtime::ProtocolObject;
use objc2_metal::MTLDevice;
use tensa_core::{MacosVmCounters, MemoryPressure, MemoryTelemetry};

const HOST_VM_INFO64: c_int = 4;
const HOST_VM_INFO64_REV1_COUNT: u32 = 38;
const HOST_VM_INFO64_REV2_COUNT: u32 = 40;
const KERN_SUCCESS: c_int = 0;
const MIB: u64 = 1024 * 1024;

/// Exact C ABI layout of macOS `struct vm_statistics64` up through revision 2
/// (`HOST_VM_INFO64_REV2_COUNT = 40` `natural_t` words, 160 bytes, universal on macOS 10.12+).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
struct VmStatistics64Rev2 {
    free_count: u32,
    active_count: u32,
    inactive_count: u32,
    wire_count: u32,
    zero_fill_count: u64,
    reactivations: u64,
    pageins: u64,
    pageouts: u64,
    faults: u64,
    cow_faults: u64,
    lookups: u64,
    hits: u64,
    purges: u64,
    purgeable_count: u32,
    speculative_count: u32,
    decompressions: u64,
    compressions: u64,
    swapins: u64,
    swapouts: u64,
    compressor_page_count: u32,
    throttled_count: u32,
    external_page_count: u32,
    internal_page_count: u32,
    total_uncompressed_pages_in_compressor: u64,
    swapped_count: u64,
}

const _: () = assert!(
    std::mem::size_of::<VmStatistics64Rev2>()
        == (HOST_VM_INFO64_REV2_COUNT as usize) * std::mem::size_of::<u32>()
);

#[allow(unsafe_code)]
unsafe extern "C" {
    fn mach_host_self() -> u32;
    fn host_statistics64(
        host_priv: u32,
        flavor: c_int,
        host_info64_out: *mut c_int,
        host_info64_out_cnt: *mut u32,
    ) -> c_int;
    fn sysctlbyname(
        name: *const c_char,
        oldp: *mut c_void,
        oldlenp: *mut usize,
        newp: *const c_void,
        newlen: usize,
    ) -> c_int;
}

fn sysctl_u64(name: &CStr) -> Option<u64> {
    let mut val: u64 = 0;
    let mut len = std::mem::size_of::<u64>();
    // SAFETY: `val` is a valid 8-byte aligned output buffer and `name` is NUL-terminated.
    #[allow(unsafe_code)]
    let rc = unsafe {
        sysctlbyname(
            name.as_ptr(),
            (&raw mut val).cast::<c_void>(),
            &raw mut len,
            std::ptr::null(),
            0,
        )
    };
    (rc == 0 && len == std::mem::size_of::<u64>()).then_some(val)
}

fn sysctl_u32(name: &CStr) -> Option<u32> {
    let mut val: u32 = 0;
    let mut len = std::mem::size_of::<u32>();
    // SAFETY: `val` is a valid 4-byte aligned output buffer and `name` is NUL-terminated.
    #[allow(unsafe_code)]
    let rc = unsafe {
        sysctlbyname(
            name.as_ptr(),
            (&raw mut val).cast::<c_void>(),
            &raw mut len,
            std::ptr::null(),
            0,
        )
    };
    (rc == 0 && len == std::mem::size_of::<u32>()).then_some(val)
}

/// Returns the active macOS VM page size in bytes (`16384` on Apple Silicon, `4096` on Intel).
#[must_use]
pub(crate) fn host_page_size() -> usize {
    sysctl_u64(c"hw.pagesize")
        .or_else(|| sysctl_u32(c"hw.pagesize").map(u64::from))
        .and_then(|v| usize::try_from(v).ok())
        .filter(|&v| v >= 4096 && v.is_power_of_two())
        .unwrap_or(16_384)
}

/// Samples live macOS unified-memory availability, global wired footprint, GPU wired ceiling,
/// and kernel memory pressure for `device`.
#[must_use]
pub(crate) fn sample_macos_memory_telemetry(
    device: &ProtocolObject<dyn MTLDevice>,
) -> Option<MemoryTelemetry> {
    let total_bytes = sysctl_u64(c"hw.memsize")?;
    let page_size = host_page_size() as u64;

    let mut stat = VmStatistics64Rev2::default();
    let mut count = HOST_VM_INFO64_REV2_COUNT;
    // SAFETY: `stat` matches `HOST_VM_INFO64_REV2_COUNT` (`40` `natural_t` words) and `count`
    // specifies its exact capacity in 32-bit words.
    #[allow(unsafe_code)]
    let rc = unsafe {
        let host = mach_host_self();
        host_statistics64(
            host,
            HOST_VM_INFO64,
            (&raw mut stat).cast::<c_int>(),
            &raw mut count,
        )
    };
    if rc != KERN_SUCCESS || count < HOST_VM_INFO64_REV1_COUNT {
        return None;
    }

    let pressure_level = sysctl_u32(c"kern.memorystatus_vm_pressure_level").unwrap_or(1);
    let pressure = MemoryPressure::from_macos_level(pressure_level);
    let memorystatus_level_pct = sysctl_u32(c"kern.memorystatus_level");
    let swapped_pages = if count >= HOST_VM_INFO64_REV2_COUNT {
        stat.swapped_count
    } else {
        0
    };

    let wired_bytes = u64::from(stat.wire_count).saturating_mul(page_size);
    let mut counters = MacosVmCounters::new(total_bytes);
    counters.free_bytes = u64::from(stat.free_count).saturating_mul(page_size);
    counters.speculative_bytes = u64::from(stat.speculative_count).saturating_mul(page_size);
    counters.active_bytes = u64::from(stat.active_count).saturating_mul(page_size);
    counters.inactive_bytes = u64::from(stat.inactive_count).saturating_mul(page_size);
    counters.wired_bytes = wired_bytes;
    counters.purgeable_bytes = u64::from(stat.purgeable_count).saturating_mul(page_size);
    counters.external_bytes = u64::from(stat.external_page_count).saturating_mul(page_size);
    counters.internal_bytes = u64::from(stat.internal_page_count).saturating_mul(page_size);
    counters.compressor_bytes = u64::from(stat.compressor_page_count).saturating_mul(page_size);
    counters.compressor_uncompressed_bytes = stat
        .total_uncompressed_pages_in_compressor
        .saturating_mul(page_size);
    counters.compressor_swapped_bytes = swapped_pages.saturating_mul(page_size);
    counters.memorystatus_level_pct = memorystatus_level_pct;
    counters.pressure = pressure;
    let available_bytes = counters.estimate_available_bytes();

    let recommended_working_set_bytes = device.recommendedMaxWorkingSetSize();
    let iogpu_wired_limit_mb = sysctl_u64(c"iogpu.wired_limit_mb")
        .or_else(|| sysctl_u32(c"iogpu.wired_limit_mb").map(u64::from))
        .unwrap_or(0);
    let wired_limit_bytes = if iogpu_wired_limit_mb > 0 {
        iogpu_wired_limit_mb.saturating_mul(MIB)
    } else {
        recommended_working_set_bytes
    };

    Some(MemoryTelemetry {
        total_bytes,
        available_bytes,
        wired_bytes,
        wired_limit_bytes,
        device_allocated_bytes: device.currentAllocatedSize() as u64,
        recommended_working_set_bytes,
        pressure,
        unified_memory: true,
    })
}

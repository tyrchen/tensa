//! Live macOS unified-memory & GPU wired-memory telemetry probe (`clade:RFC-169`,
//! `clade:DES-577`).
//!
//! Queries XNU `host_statistics64(HOST_VM_INFO64)` and `sysctlbyname` (`hw.memsize`,
//! `hw.pagesize`, `kern.memorystatus_vm_pressure_level`, `iogpu.wired_limit_mb`) with zero
//! external C crate dependencies.

use std::ffi::{CStr, c_char, c_int, c_void};

use objc2::runtime::ProtocolObject;
use objc2_metal::MTLDevice;
use tensa_core::{MemoryPressure, MemoryTelemetry};

const HOST_VM_INFO64: c_int = 4;
const KERN_SUCCESS: c_int = 0;
const MIB: u64 = 1024 * 1024;

/// Exact C ABI layout of macOS `struct vm_statistics64` up through revision 1
/// (`HOST_VM_INFO64_REV1_COUNT = 38` `natural_t` words, 152 bytes, universal on macOS 12–27+).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
struct VmStatistics64Rev1 {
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
}

const _: () = assert!(std::mem::size_of::<VmStatistics64Rev1>() == 38 * std::mem::size_of::<u32>());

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

    let mut stat = VmStatistics64Rev1::default();
    let mut count = (std::mem::size_of::<VmStatistics64Rev1>() / std::mem::size_of::<u32>()) as u32;
    // SAFETY: `stat` matches `HOST_VM_INFO64_REV1_COUNT` (`38` `natural_t` words) and `count`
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
    if rc != KERN_SUCCESS {
        return None;
    }

    let wired_bytes = u64::from(stat.wire_count).saturating_mul(page_size);
    let internal_bytes = u64::from(stat.internal_page_count).saturating_mul(page_size);
    let compressor_bytes = u64::from(stat.compressor_page_count).saturating_mul(page_size);
    let free_bytes = u64::from(stat.free_count).saturating_mul(page_size);
    let purgeable_bytes = u64::from(stat.purgeable_count).saturating_mul(page_size);
    let external_bytes = u64::from(stat.external_page_count).saturating_mul(page_size);

    // Conservative dual estimate:
    // 1) `total - (wired + anonymous_internal + compressor)`
    // 2) `free + purgeable + external(clean file-backed)`
    // Taking the minimum prevents over-reporting available memory during transient accounting lag.
    let used_non_reclaimable = wired_bytes
        .saturating_add(internal_bytes)
        .saturating_add(compressor_bytes);
    let avail_by_subtraction = total_bytes.saturating_sub(used_non_reclaimable);
    let avail_by_reclaimable = free_bytes
        .saturating_add(purgeable_bytes)
        .saturating_add(external_bytes);
    let available_bytes = avail_by_subtraction.min(avail_by_reclaimable);

    let recommended_working_set_bytes = device.recommendedMaxWorkingSetSize();
    let iogpu_wired_limit_mb = sysctl_u64(c"iogpu.wired_limit_mb")
        .or_else(|| sysctl_u32(c"iogpu.wired_limit_mb").map(u64::from))
        .unwrap_or(0);
    let wired_limit_bytes = if iogpu_wired_limit_mb > 0 {
        iogpu_wired_limit_mb.saturating_mul(MIB)
    } else {
        recommended_working_set_bytes
    };

    let pressure_level = sysctl_u32(c"kern.memorystatus_vm_pressure_level").unwrap_or(1);
    let pressure = MemoryPressure::from_macos_level(pressure_level);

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

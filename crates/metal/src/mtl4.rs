//! Native Metal 4 (macOS 26+) command queue, argument table, residency tracker, bump uniform ring,
//! and short-horizon `MTLSharedEvent` polling runtime (`clade:RES-236` P0-3).
//!
//! Safety & M1–M4 compatibility guarantees:
//! - Instantiates `MTL4ArgumentTableDescriptor` strictly via runtime `AnyClass::get(...)` lookup
//!   (ZERO strong `OBJC_CLASS_$_MTL4*` linker symbols), so the exact same binary launches and runs
//!   cleanly on macOS 12–15 (M1–M4) where `try_create` returns `None` and `MetalContext` falls back
//!   transparently to Metal 3.
//! - Lock-free hot-path residency: each [`Mtl4TrackedAllocation`] uses an `AtomicBool` so repeated
//!   `set_buffer` bindings take zero locks and remove themselves cleanly on `Drop`, preserving
//!   `tensa`'s `0.00 GiB` unload guarantee.

use std::{
    fmt,
    ptr::NonNull,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use objc2::{
    msg_send,
    rc::Retained,
    runtime::{AnyClass, ProtocolObject},
    sel,
};
use objc2_foundation::NSObjectProtocol;
use objc2_metal::{
    MTL4ArgumentTable, MTL4ArgumentTableDescriptor, MTL4CommandAllocator, MTL4CommandBuffer,
    MTL4CommandEncoder, MTL4CommandQueue, MTL4ComputeCommandEncoder, MTL4VisibilityOptions,
    MTLAllocation, MTLBuffer, MTLCommandBuffer, MTLDevice, MTLEvent, MTLResidencySet,
    MTLResidencySetDescriptor, MTLResourceOptions, MTLSharedEvent, MTLSize, MTLStages,
};
use tensa_core::{BackendError, Result};

/// Maximum buffer-binding slots per `MTL4ArgumentTable` (hardware maximum = 31).
const MAX_BUFFER_BIND_COUNT: usize = 31;
/// Size of each slot's bump-allocated uniform ring buffer (4 MiB -> >65,000 `set_bytes` calls).
const UNIFORM_RING_BYTES: usize = 4 * 1024 * 1024;
/// Direct-mapped inline constant deduplication table size (power of two).
const INLINE_DEDUP_SLOTS: usize = 32;
/// Maximum inline constant struct size eligible for uniform-ring deduplication.
const INLINE_DEDUP_MAX_BYTES: usize = 64;
/// Number of reusable command encoding slots (supports 1-step CPU–GPU overlap).
const SLOT_COUNT: usize = 2;
/// Short-horizon spin-yield deadline before falling back to kernel blocking wait.
const POLL_DEADLINE: Duration = Duration::from_millis(20);
/// Hard GPU command timeout matching Metal 3 behavior.
const WAIT_TIMEOUT_MS: u64 = 60_000;

fn env_is_zero(name: &str) -> bool {
    std::env::var(name).ok().as_deref() == Some("0")
}

/// Shared residency set for dynamically bound buffers on an `MTL4CommandQueue`.
pub(crate) struct Mtl4ResidencyTracker {
    res_set: Mutex<ResidencyInner>,
    ev: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    last_submitted_val: AtomicU64,
}

struct ResidencyInner {
    set: Retained<ProtocolObject<dyn MTLResidencySet>>,
    dirty: bool,
}

// SAFETY: `MTLResidencySet` mutations are serialized by `Mutex`; `MTLSharedEvent` is thread-safe.
#[allow(unsafe_code)]
unsafe impl Send for Mtl4ResidencyTracker {}
#[allow(unsafe_code)]
unsafe impl Sync for Mtl4ResidencyTracker {}

impl Mtl4ResidencyTracker {
    fn add_buffer(&self, raw: &ProtocolObject<dyn MTLBuffer>) {
        if let Ok(mut guard) = self.res_set.lock() {
            let alloc: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(raw);
            guard.set.addAllocation(alloc);
            guard.dirty = true;
        }
    }

    fn remove_buffer(&self, raw: &ProtocolObject<dyn MTLBuffer>) {
        // Wait for any in-flight MTL4 command buffer before revoking GPU residency of a dropped
        // allocation so asynchronous batches never hit a GPU page fault.
        let target = self.last_submitted_val.load(Ordering::Acquire);
        if target > 0 && self.ev.signaledValue() < target {
            let _ = self
                .ev
                .waitUntilSignaledValue_timeoutMS(target, WAIT_TIMEOUT_MS);
        }
        if let Ok(mut guard) = self.res_set.lock() {
            let alloc: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(raw);
            guard.set.removeAllocation(alloc);
            guard.set.commit();
            guard.dirty = false;
        }
    }

    pub(crate) fn flush_if_dirty(&self) {
        if let Ok(mut guard) = self.res_set.lock()
            && guard.dirty
        {
            guard.set.commit();
            guard.dirty = false;
        }
    }

    fn note_submitted(&self, val: u64) {
        self.last_submitted_val.fetch_max(val, Ordering::Release);
    }
}

/// Per-`MTLBuffer` residency token shared across zero-copy `slice_owned` handles.
///
/// Hot-path `ensure_resident` performs a single lock-free `AtomicBool::load(Acquire)` once bound.
/// Dropping the final owning `MetalBuffer` removes the buffer from the Metal 4 residency set so
/// GPU memory reclaims cleanly back to `0.00 GiB`.
pub(crate) struct Mtl4TrackedAllocation {
    raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    gpu_addr: u64,
    registered: AtomicBool,
    tracker: Arc<Mtl4ResidencyTracker>,
}

// SAFETY: `MTLBuffer` is thread-safe; `registered` and `tracker` synchronize residency state.
#[allow(unsafe_code)]
unsafe impl Send for Mtl4TrackedAllocation {}
#[allow(unsafe_code)]
unsafe impl Sync for Mtl4TrackedAllocation {}

impl Mtl4TrackedAllocation {
    pub(crate) fn new(
        raw: Retained<ProtocolObject<dyn MTLBuffer>>,
        tracker: Arc<Mtl4ResidencyTracker>,
    ) -> Self {
        let gpu_addr = raw.gpuAddress();
        Self {
            raw,
            gpu_addr,
            registered: AtomicBool::new(false),
            tracker,
        }
    }

    /// Lock-free fast path returning the buffer's base GPU virtual address, lazily adding it to
    /// the Metal 4 residency set on first use.
    #[inline]
    pub(crate) fn ensure_resident(&self) -> u64 {
        if !self.registered.load(Ordering::Acquire) && !self.registered.swap(true, Ordering::AcqRel)
        {
            self.tracker.add_buffer(&self.raw);
        }
        self.gpu_addr
    }
}

impl Drop for Mtl4TrackedAllocation {
    fn drop(&mut self) {
        if self.registered.load(Ordering::Acquire) {
            self.tracker.remove_buffer(&self.raw);
        }
    }
}

/// One reusable Metal 4 encoding slot (`allocator + command buffer + argument table + uniform
/// ring`).
pub(crate) struct Mtl4Slot {
    alloc: Retained<ProtocolObject<dyn MTL4CommandAllocator>>,
    cb: Retained<ProtocolObject<dyn MTL4CommandBuffer>>,
    arg_table: Retained<ProtocolObject<dyn MTL4ArgumentTable>>,
    uniforms: Retained<ProtocolObject<dyn MTLBuffer>>,
    uniform_ptr: NonNull<u8>,
    uniform_gpu: u64,
    uniform_cap: usize,
    uniform_cursor: usize,
    last_ev_val: u64,
    /// Per-slot shadow cache of the currently bound GPU virtual address in `arg_table`.
    bound_addrs: [u64; MAX_BUFFER_BIND_COUNT],
    /// Bitmask of buffer slots whose `bound_addrs[i]` entry is valid in the active command buffer.
    bound_mask: u32,
    /// Direct-mapped cache deduplicating identical `<= 64 B` uniform structs across layers.
    inline_dedup: [InlineDedupEntry; INLINE_DEDUP_SLOTS],
}

// SAFETY: A slot is exclusively owned by either the pool `Mutex` or one active `Mtl4Batch` /
// `Mtl4Pending` at any instant; never aliased across threads.
#[allow(unsafe_code)]
unsafe impl Send for Mtl4Slot {}

impl Mtl4Slot {
    fn new(
        device: &ProtocolObject<dyn MTLDevice>,
        atd_cls: &AnyClass,
        tracker: &Mtl4ResidencyTracker,
    ) -> Option<Self> {
        // SAFETY: `atd_cls` is verified non-null `MTL4ArgumentTableDescriptor` runtime class.
        #[allow(unsafe_code)]
        let atd: Option<Retained<MTL4ArgumentTableDescriptor>> = unsafe { msg_send![atd_cls, new] };
        let atd = atd?;
        atd.setMaxBufferBindCount(MAX_BUFFER_BIND_COUNT);
        let arg_table = device.newArgumentTableWithDescriptor_error(&atd).ok()?;
        let alloc = device.newCommandAllocator()?;
        let cb = device.newCommandBuffer()?;
        let uniforms = device.newBufferWithLength_options(
            UNIFORM_RING_BYTES,
            MTLResourceOptions::StorageModeShared
                .union(MTLResourceOptions::HazardTrackingModeUntracked),
        )?;
        tracker.add_buffer(&uniforms);
        let uniform_ptr = uniforms.contents().cast::<u8>();
        let uniform_gpu = uniforms.gpuAddress();
        Some(Self {
            alloc,
            cb,
            arg_table,
            uniforms,
            uniform_ptr,
            uniform_gpu,
            uniform_cap: UNIFORM_RING_BYTES,
            uniform_cursor: 0,
            last_ev_val: 0,
            bound_addrs: [0_u64; MAX_BUFFER_BIND_COUNT],
            bound_mask: 0,
            inline_dedup: [InlineDedupEntry::EMPTY; INLINE_DEDUP_SLOTS],
        })
    }
}

/// Shared native Metal 4 runtime owned by [`crate::MetalContext`] on macOS 26+ Apple Silicon.
pub(crate) struct Mtl4Runtime {
    q4: Retained<ProtocolObject<dyn MTL4CommandQueue>>,
    tracker: Arc<Mtl4ResidencyTracker>,
    ev: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    ev_val: AtomicU64,
    // Serializes `(flush_if_dirty, commit_count, ev_val++, signalEvent_value)` so concurrent
    // threads never invert signal values on `q4` and prematurely wake another thread's wait.
    submit_lock: Mutex<()>,
    // Boxed so checking out/returning a slot moves an 8-byte pointer instead of the 2.9 KiB
    // shadow-cache/inline-dedup state, keeping `Mtl4Batch` tiny inside `BatchInner`.
    #[allow(clippy::vec_box)]
    slots: Mutex<Vec<Box<Mtl4Slot>>>,
    poll_enabled: bool,
    vis_opt: MTL4VisibilityOptions,
}

impl fmt::Debug for Mtl4Runtime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Mtl4Runtime")
            .field("poll_enabled", &self.poll_enabled)
            .field("vis_opt", &self.vis_opt)
            .finish()
    }
}

// SAFETY: `MTL4CommandQueue` and `MTLSharedEvent` are thread-safe; `slots` and `tracker` use locks.
#[allow(unsafe_code)]
unsafe impl Send for Mtl4Runtime {}
#[allow(unsafe_code)]
unsafe impl Sync for Mtl4Runtime {}

impl Mtl4Runtime {
    /// Probes runtime Metal 4 support on `device` without emitting any link-time Metal 4 class
    /// symbols. Returns `None` on macOS 12–15 (M1–M4) or when `TENSA_MTL4=0`.
    pub(crate) fn try_create(device: &ProtocolObject<dyn MTLDevice>) -> Option<Arc<Self>> {
        if env_is_zero("TENSA_MTL4") {
            return None;
        }
        let atd_cls = AnyClass::get(c"MTL4ArgumentTableDescriptor")?;
        if !device.respondsToSelector(sel!(newMTL4CommandQueue))
            || !device.respondsToSelector(sel!(newCommandAllocator))
            || !device.respondsToSelector(sel!(newCommandBuffer))
            || !device.respondsToSelector(sel!(newArgumentTableWithDescriptor:error:))
            || !device.respondsToSelector(sel!(newResidencySetWithDescriptor:error:))
        {
            return None;
        }
        let q4 = device.newMTL4CommandQueue()?;
        let ev = device.newSharedEvent()?;
        let rsd = MTLResidencySetDescriptor::new();
        // SAFETY: valid initial capacity hint.
        #[allow(unsafe_code)]
        unsafe {
            rsd.setInitialCapacity(1024);
        }
        let rset = device.newResidencySetWithDescriptor_error(&rsd).ok()?;
        rset.requestResidency();
        q4.addResidencySet(&rset);

        let tracker = Arc::new(Mtl4ResidencyTracker {
            res_set: Mutex::new(ResidencyInner {
                set: rset,
                dirty: false,
            }),
            ev: ev.clone(),
            last_submitted_val: AtomicU64::new(0),
        });

        let mut slots = Vec::with_capacity(SLOT_COUNT);
        for _ in 0..SLOT_COUNT {
            let Some(slot) = Mtl4Slot::new(device, atd_cls, &tracker) else {
                // Cleanly detach residency set before aborting MTL4 init.
                if let Ok(guard) = tracker.res_set.lock() {
                    guard.set.endResidency();
                    q4.removeResidencySet(&guard.set);
                }
                return None;
            };
            slots.push(Box::new(slot));
        }
        tracker.flush_if_dirty();

        let poll_enabled = !env_is_zero("TENSA_MTL4_POLL");
        let vis_opt = match std::env::var("TENSA_MTL4_VIS").ok().as_deref() {
            Some("none") => MTL4VisibilityOptions::None,
            _ => MTL4VisibilityOptions::Device,
        };

        Some(Arc::new(Self {
            q4,
            tracker,
            ev,
            ev_val: AtomicU64::new(0),
            submit_lock: Mutex::new(()),
            slots: Mutex::new(slots),
            poll_enabled,
            vis_opt,
        }))
    }

    pub(crate) fn queue_retained(&self) -> Retained<ProtocolObject<dyn MTL4CommandQueue>> {
        self.q4.clone()
    }

    pub(crate) fn encode_wait_on_cmd_buf(
        &self,
        cmd_buf: &ProtocolObject<dyn objc2_metal::MTLCommandBuffer>,
    ) {
        let latest = self.ev_val.load(Ordering::Acquire);
        if latest > 0 && self.ev.signaledValue() < latest {
            let ev_base: &ProtocolObject<dyn MTLEvent> = ProtocolObject::from_ref(&*self.ev);
            cmd_buf.encodeWaitForEvent_value(ev_base, latest);
        }
    }

    pub(crate) fn tracker(&self) -> &Arc<Mtl4ResidencyTracker> {
        &self.tracker
    }

    /// Attempts to check out a reusable Metal 4 encoding slot. Returns `None` if all slots are
    /// currently checked out by concurrent in-flight batches (caller falls back to Metal 3).
    pub(crate) fn try_begin_batch(self: &Arc<Self>, concurrent: bool) -> Result<Option<Mtl4Batch>> {
        let maybe_slot = self.slots.lock().ok().and_then(|mut s| s.pop());
        let Some(mut slot) = maybe_slot else {
            return Ok(None);
        };
        if slot.last_ev_val > 0 && self.ev.signaledValue() < slot.last_ev_val {
            self.wait_for_value(slot.last_ev_val)?;
        }
        slot.alloc.reset();
        slot.uniform_cursor = 0;
        slot.bound_mask = 0;
        for entry in &mut slot.inline_dedup {
            entry.len = 0;
        }
        slot.cb.beginCommandBufferWithAllocator(&slot.alloc);
        let Some(enc) = slot.cb.computeCommandEncoder() else {
            slot.cb.endCommandBuffer();
            if let Ok(mut s) = self.slots.lock() {
                s.push(slot);
            }
            return Err(BackendError::CreationFailed(
                "MTL4CommandBuffer::computeCommandEncoder returned nil".to_owned(),
            ));
        };
        enc.setArgumentTable(Some(&slot.arg_table));
        let stages = MTLStages::Dispatch.union(MTLStages::Blit);
        enc.barrierAfterQueueStages_beforeStages_visibilityOptions(
            stages,
            stages,
            MTL4VisibilityOptions::Device,
        );
        Ok(Some(Mtl4Batch {
            rt: Arc::clone(self),
            slot: Some(slot),
            enc: Some(enc),
            concurrent,
            last_pipeline: None,
            dispatch_count: 0,
            dispatches_since_barrier: 0,
            barrier_count: 0,
        }))
    }

    fn return_slot(&self, slot: Box<Mtl4Slot>) {
        if let Ok(mut s) = self.slots.lock() {
            s.push(slot);
        }
    }

    fn wait_for_value(&self, val: u64) -> Result<()> {
        if self.ev.signaledValue() >= val {
            return Ok(());
        }
        if self.poll_enabled {
            let start = Instant::now();
            let mut spins = 0_u32;
            while self.ev.signaledValue() < val {
                spins = spins.wrapping_add(1);
                if (spins & 63) == 0 && start.elapsed() >= POLL_DEADLINE {
                    if !self
                        .ev
                        .waitUntilSignaledValue_timeoutMS(val, WAIT_TIMEOUT_MS)
                    {
                        return Err(BackendError::Execution(
                            "Metal 4 command timed out waiting on MTLSharedEvent".to_owned(),
                        ));
                    }
                    return Ok(());
                }
                std::thread::yield_now();
            }
            return Ok(());
        }
        if !self
            .ev
            .waitUntilSignaledValue_timeoutMS(val, WAIT_TIMEOUT_MS)
        {
            return Err(BackendError::Execution(
                "Metal 4 command timed out waiting on MTLSharedEvent".to_owned(),
            ));
        }
        Ok(())
    }
}

impl Drop for Mtl4Runtime {
    fn drop(&mut self) {
        let latest = self.ev_val.load(Ordering::Acquire);
        if latest > 0 && self.ev.signaledValue() < latest {
            let _ = self.ev.waitUntilSignaledValue_timeoutMS(latest, 5_000);
        }
        if let Ok(mut slots) = self.slots.lock() {
            for slot in slots.drain(..) {
                self.tracker.remove_buffer(&slot.uniforms);
            }
        }
        if let Ok(guard) = self.tracker.res_set.lock() {
            guard.set.endResidency();
            self.q4.removeResidencySet(&guard.set);
        }
    }
}

#[derive(Clone, Copy)]
struct InlineDedupEntry {
    len: u16,
    bytes: [u8; INLINE_DEDUP_MAX_BYTES],
    gpu_addr: u64,
}

impl InlineDedupEntry {
    const EMPTY: Self = Self {
        len: 0,
        bytes: [0; INLINE_DEDUP_MAX_BYTES],
        gpu_addr: 0,
    };
}

/// Fast FNV-1a mix for small (`<= 64 B`) inline kernel parameter structs.
#[inline]
fn hash_inline_bytes(bytes: &[u8]) -> usize {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    ((h ^ (h >> 16)) as usize) & (INLINE_DEDUP_SLOTS - 1)
}

/// Active native Metal 4 compute batch using `MTL4ArgumentTable` + Bump Uniform Ring.
pub(crate) struct Mtl4Batch {
    rt: Arc<Mtl4Runtime>,
    slot: Option<Box<Mtl4Slot>>,
    enc: Option<Retained<ProtocolObject<dyn MTL4ComputeCommandEncoder>>>,
    concurrent: bool,
    last_pipeline: Option<*const ProtocolObject<dyn objc2_metal::MTLComputePipelineState>>,
    pub(crate) dispatch_count: usize,
    pub(crate) dispatches_since_barrier: usize,
    pub(crate) barrier_count: usize,
}

impl fmt::Debug for Mtl4Batch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Mtl4Batch")
            .field("concurrent", &self.concurrent)
            .field("dispatch_count", &self.dispatch_count)
            .field("barrier_count", &self.barrier_count)
            .field("open", &self.enc.is_some())
            .finish()
    }
}

impl Mtl4Batch {
    fn enc(&self) -> Result<&ProtocolObject<dyn MTL4ComputeCommandEncoder>> {
        self.enc.as_deref().ok_or_else(|| {
            BackendError::Execution("Metal 4 compute encoder already ended".to_owned())
        })
    }

    pub(crate) fn set_pipeline(
        &mut self,
        pso: &ProtocolObject<dyn objc2_metal::MTLComputePipelineState>,
    ) -> Result<()> {
        let ptr: *const _ = pso;
        if self.last_pipeline == Some(ptr) {
            return Ok(());
        }
        self.enc()?.setComputePipelineState(pso);
        self.last_pipeline = Some(ptr);
        Ok(())
    }

    pub(crate) fn set_buffer_addr(&mut self, index: usize, gpu_addr: u64) -> Result<()> {
        if index >= MAX_BUFFER_BIND_COUNT {
            return Err(BackendError::InvalidArgs {
                kernel: "Mtl4Batch::set_buffer_addr",
                reason: format!("buffer index {index} >= {MAX_BUFFER_BIND_COUNT}"),
            });
        }
        let slot = self
            .slot
            .as_mut()
            .ok_or_else(|| BackendError::Execution("Metal 4 slot already released".to_owned()))?;
        let bit = 1_u32 << index;
        if (slot.bound_mask & bit) != 0 && slot.bound_addrs[index] == gpu_addr {
            return Ok(());
        }
        // SAFETY: `index < MAX_BUFFER_BIND_COUNT` and `gpu_addr` points into a resident buffer.
        #[allow(unsafe_code)]
        unsafe {
            slot.arg_table.setAddress_atIndex(gpu_addr, index);
        }
        slot.bound_addrs[index] = gpu_addr;
        slot.bound_mask |= bit;
        Ok(())
    }

    pub(crate) fn set_bytes<T: Copy>(&mut self, index: usize, value: &T) -> Result<()> {
        let len = std::mem::size_of::<T>();
        if len > 4096 {
            return Err(BackendError::InvalidArgs {
                kernel: "Mtl4Batch::set_bytes",
                reason: format!("inline constant struct {len}B exceeds 4096B Metal limit"),
            });
        }
        if index >= MAX_BUFFER_BIND_COUNT {
            return Err(BackendError::InvalidArgs {
                kernel: "Mtl4Batch::set_bytes",
                reason: format!("buffer index {index} >= {MAX_BUFFER_BIND_COUNT}"),
            });
        }
        if len > 0 && len <= INLINE_DEDUP_MAX_BYTES {
            // SAFETY: `value` is `Copy` and initialized for `len` bytes; we only read raw bytes
            // into a stack buffer for exact equality comparison (never mutating `value`).
            let mut tmp = [0_u8; INLINE_DEDUP_MAX_BYTES];
            #[allow(unsafe_code)]
            unsafe {
                std::ptr::copy_nonoverlapping(
                    std::ptr::from_ref(value).cast::<u8>(),
                    tmp.as_mut_ptr(),
                    len,
                );
            }
            let h = hash_inline_bytes(&tmp[..len]);
            let gpu_addr = {
                let slot = self.slot.as_mut().ok_or_else(|| {
                    BackendError::Execution("Metal 4 slot already released".to_owned())
                })?;
                let entry = &slot.inline_dedup[h];
                if usize::from(entry.len) == len && entry.bytes[..len] == tmp[..len] {
                    entry.gpu_addr
                } else {
                    let aligned = (len + 15) & !15;
                    if slot.uniform_cursor.saturating_add(aligned) > slot.uniform_cap {
                        return Err(BackendError::Execution(format!(
                            "Metal 4 uniform ring buffer overflow ({} + {aligned} > {})",
                            slot.uniform_cursor, slot.uniform_cap
                        )));
                    }
                    let off = slot.uniform_cursor;
                    slot.uniform_cursor += aligned;
                    let addr = slot.uniform_gpu + (off as u64);
                    // SAFETY: `off + len <= uniform_cap`; `uniform_ptr` is uniquely owned by slot.
                    #[allow(unsafe_code)]
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            tmp.as_ptr(),
                            slot.uniform_ptr.as_ptr().add(off),
                            len,
                        );
                    }
                    slot.inline_dedup[h] = InlineDedupEntry {
                        len: len as u16,
                        bytes: tmp,
                        gpu_addr: addr,
                    };
                    addr
                }
            };
            return self.set_buffer_addr(index, gpu_addr);
        }
        let aligned = (len + 15) & !15;
        let slot = self
            .slot
            .as_mut()
            .ok_or_else(|| BackendError::Execution("Metal 4 slot already released".to_owned()))?;
        if slot.uniform_cursor.saturating_add(aligned) > slot.uniform_cap {
            return Err(BackendError::Execution(format!(
                "Metal 4 uniform ring buffer overflow ({} + {aligned} > {})",
                slot.uniform_cursor, slot.uniform_cap
            )));
        }
        let off = slot.uniform_cursor;
        slot.uniform_cursor += aligned;
        let gpu_addr = slot.uniform_gpu + (off as u64);
        // SAFETY: `off + len <= uniform_cap`; `uniform_ptr` is uniquely owned by this slot until
        // GPU completion; `value` is a live `Copy` reference of `len` bytes.
        #[allow(unsafe_code)]
        unsafe {
            std::ptr::copy_nonoverlapping(
                std::ptr::from_ref(value).cast::<u8>(),
                slot.uniform_ptr.as_ptr().add(off),
                len,
            );
        }
        self.set_buffer_addr(index, gpu_addr)
    }

    pub(crate) fn dispatch_threads(
        &mut self,
        grid: (usize, usize, usize),
        tg: (usize, usize, usize),
    ) -> Result<()> {
        let concurrent = self.concurrent;
        let vis_opt = self.rt.vis_opt;
        {
            let enc = self.enc()?;
            enc.dispatchThreads_threadsPerThreadgroup(
                MTLSize {
                    width: grid.0,
                    height: grid.1,
                    depth: grid.2,
                },
                MTLSize {
                    width: tg.0,
                    height: tg.1,
                    depth: tg.2,
                },
            );
            if !concurrent {
                enc.barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions(
                    MTLStages::Dispatch,
                    MTLStages::Dispatch,
                    vis_opt,
                );
            }
        }
        self.dispatch_count = self.dispatch_count.saturating_add(1);
        self.dispatches_since_barrier = if concurrent {
            self.dispatches_since_barrier.saturating_add(1)
        } else {
            0
        };
        Ok(())
    }

    pub(crate) fn dispatch_threadgroups(
        &mut self,
        tgs: (usize, usize, usize),
        tg: (usize, usize, usize),
    ) -> Result<()> {
        let concurrent = self.concurrent;
        let vis_opt = self.rt.vis_opt;
        {
            let enc = self.enc()?;
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: tgs.0,
                    height: tgs.1,
                    depth: tgs.2,
                },
                MTLSize {
                    width: tg.0,
                    height: tg.1,
                    depth: tg.2,
                },
            );
            if !concurrent {
                enc.barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions(
                    MTLStages::Dispatch,
                    MTLStages::Dispatch,
                    vis_opt,
                );
            }
        }
        self.dispatch_count = self.dispatch_count.saturating_add(1);
        self.dispatches_since_barrier = if concurrent {
            self.dispatches_since_barrier.saturating_add(1)
        } else {
            0
        };
        Ok(())
    }

    pub(crate) fn barrier(&mut self) -> Result<()> {
        if self.concurrent && self.dispatches_since_barrier > 0 {
            self.enc()?
                .barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions(
                    MTLStages::Dispatch,
                    MTLStages::Dispatch,
                    self.rt.vis_opt,
                );
            self.barrier_count = self.barrier_count.saturating_add(1);
            self.dispatches_since_barrier = 0;
        }
        Ok(())
    }

    pub(crate) fn commit_async(mut self) -> Mtl4Pending {
        if let Some(enc) = self.enc.take() {
            enc.endEncoding();
        }
        let Some(mut slot) = self.slot.take() else {
            return Mtl4Pending {
                rt: Arc::clone(&self.rt),
                slot: None,
                ev_val: 0,
            };
        };
        slot.cb.endCommandBuffer();
        let val = {
            let _submit_guard = self
                .rt
                .submit_lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.rt.tracker.flush_if_dirty();
            let ev_base: &ProtocolObject<dyn MTLEvent> = ProtocolObject::from_ref(&*self.rt.ev);
            let prev = self.rt.ev_val.load(Ordering::Acquire);
            if prev > 0 {
                self.rt.q4.waitForEvent_value(ev_base, prev);
            }
            let cb_ptr = NonNull::from(&*slot.cb);
            let arr: [NonNull<ProtocolObject<dyn MTL4CommandBuffer>>; 1] = [cb_ptr];
            // SAFETY: `arr` points to one valid, ended `MTL4CommandBuffer` owned by `slot`.
            #[allow(unsafe_code)]
            unsafe {
                self.rt
                    .q4
                    .commit_count(NonNull::new_unchecked(arr.as_ptr().cast_mut()), 1);
            }
            let val = self.rt.ev_val.fetch_add(1, Ordering::AcqRel) + 1;
            self.rt.q4.signalEvent_value(ev_base, val);
            self.rt.tracker.note_submitted(val);
            val
        };
        slot.last_ev_val = val;
        Mtl4Pending {
            rt: Arc::clone(&self.rt),
            slot: Some(slot),
            ev_val: val,
        }
    }
}

impl Drop for Mtl4Batch {
    fn drop(&mut self) {
        if let Some(enc) = self.enc.take() {
            enc.endEncoding();
        }
        if let Some(slot) = self.slot.take() {
            slot.cb.endCommandBuffer();
            self.rt.return_slot(slot);
        }
    }
}

/// Asynchronous handle for a committed Metal 4 command buffer.
pub(crate) struct Mtl4Pending {
    rt: Arc<Mtl4Runtime>,
    slot: Option<Box<Mtl4Slot>>,
    ev_val: u64,
}

impl fmt::Debug for Mtl4Pending {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Mtl4Pending")
            .field("ev_val", &self.ev_val)
            .finish()
    }
}

impl Mtl4Pending {
    pub(crate) fn wait(mut self) -> Result<()> {
        let res = self.rt.wait_for_value(self.ev_val);
        if let Some(slot) = self.slot.take() {
            self.rt.return_slot(slot);
        }
        res
    }
}

impl Drop for Mtl4Pending {
    fn drop(&mut self) {
        if let Some(slot) = self.slot.take() {
            self.rt.return_slot(slot);
        }
    }
}

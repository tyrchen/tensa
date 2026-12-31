//! CPU compute context, kernel dispatch arguments, dynamic kernel library, and [`Backend`]
//! implementation (`clade:DES-497`).

use std::{
    collections::HashMap,
    fmt,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use tensa_core::{
    Backend, BackendError, BatchOptions, DeviceBuffer, DeviceCaps, DeviceKind, KernelLibrary,
    Placement, PodElement, ResidencySet, Result,
};

use crate::{
    batch::CpuCommandBatch,
    buffer::{AlignedStorage, CpuBuffer, CpuView},
};

/// Maximum number of kernel argument binding slots per dispatch (matching Metal/CUDA encoders).
pub(crate) const MAX_BINDING_SLOTS: usize = 32;
/// Maximum inline uniform payload size in bytes (4 KiB, matching Metal `setBytes`).
pub(crate) const MAX_INLINE_BYTES: usize = 4096;

/// Maximum inline uniform payload stored directly on the stack inside [`BoundArg`] (covers
/// `BinaryBroadcastParams`, `BmmParams`, `StridedBmmParams`, `AdamWParams`, `SdpaParams`,
/// `NormParams`, and `AdaLnParams` without heap allocation).
pub(crate) const STACK_INLINE_BYTES: usize = 128;

/// One bound argument captured for a CPU kernel dispatch.
#[derive(Clone)]
#[allow(clippy::large_enum_variant)]
pub(crate) enum BoundArg {
    Buffer {
        ptr: *mut u8,
        len_bytes: usize,
    },
    InlineBytes {
        buf: [u8; STACK_INLINE_BYTES],
        len: u16,
    },
    HeapBytes(Vec<u8>),
}

// SAFETY: `BoundArg::Buffer` pointers originate from `CpuBuffer`/`AlignedStorage` owned by the
// caller across batch commit, matching GPU command buffer lifetimes.
#[allow(unsafe_code)]
unsafe impl Send for BoundArg {}
#[allow(unsafe_code)]
unsafe impl Sync for BoundArg {}

/// Safe, bounds-checked argument view passed into every [`CpuKernel`] entry point.
pub struct CpuDispatchArgs<'a> {
    kernel_name: &'a str,
    args: &'a [Option<BoundArg>; MAX_BINDING_SLOTS],
    grid: (usize, usize, usize),
    threadgroups: (usize, usize, usize),
    threadgroup: (usize, usize, usize),
}

impl fmt::Debug for CpuDispatchArgs<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CpuDispatchArgs")
            .field("kernel_name", &self.kernel_name)
            .field("grid", &self.grid)
            .field("threadgroups", &self.threadgroups)
            .field("threadgroup", &self.threadgroup)
            .finish()
    }
}

impl<'a> CpuDispatchArgs<'a> {
    pub(crate) const fn new(
        kernel_name: &'a str,
        args: &'a [Option<BoundArg>; MAX_BINDING_SLOTS],
        grid: (usize, usize, usize),
        threadgroups: (usize, usize, usize),
        threadgroup: (usize, usize, usize),
    ) -> Self {
        Self {
            kernel_name,
            args,
            grid,
            threadgroups,
            threadgroup,
        }
    }

    /// Name of the kernel being executed.
    #[must_use]
    pub const fn kernel_name(&self) -> &str {
        self.kernel_name
    }

    /// Logical dispatch grid `(x, y, z)`.
    #[must_use]
    pub const fn grid(&self) -> (usize, usize, usize) {
        self.grid
    }

    /// Number of dispatched threadgroups `(x, y, z)`.
    #[must_use]
    pub const fn threadgroups(&self) -> (usize, usize, usize) {
        self.threadgroups
    }

    /// Threadgroup shape `(x, y, z)`.
    #[must_use]
    pub const fn threadgroup(&self) -> (usize, usize, usize) {
        self.threadgroup
    }

    fn raw_buffer(&self, index: usize) -> Result<(*mut u8, usize)> {
        match self.args.get(index).and_then(Option::as_ref) {
            Some(BoundArg::Buffer { ptr, len_bytes }) => Ok((*ptr, *len_bytes)),
            Some(BoundArg::InlineBytes { .. } | BoundArg::HeapBytes(_)) => {
                Err(BackendError::InvalidArgs {
                    kernel: "CpuDispatchArgs::buffer",
                    reason: format!(
                        "kernel `{}` slot {index} holds inline bytes, expected buffer",
                        self.kernel_name
                    ),
                })
            }
            None => Err(BackendError::InvalidArgs {
                kernel: "CpuDispatchArgs::buffer",
                reason: format!(
                    "kernel `{}` missing buffer at slot {index}",
                    self.kernel_name
                ),
            }),
        }
    }

    /// Returns an immutable typed slice covering the first `count` elements of buffer slot `index`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if the slot is missing, misaligned, or too small.
    pub fn buffer_slice<T: PodElement>(&self, index: usize, count: usize) -> Result<&[T]> {
        let (ptr, len_bytes) = self.raw_buffer(index)?;
        if count == 0 {
            return Ok(&[]);
        }
        let elem_size = std::mem::size_of::<T>();
        let needed = count
            .checked_mul(elem_size)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "CpuDispatchArgs::buffer_slice",
                reason: "element byte length overflow".to_owned(),
            })?;
        if needed > len_bytes {
            return Err(BackendError::InvalidArgs {
                kernel: "CpuDispatchArgs::buffer_slice",
                reason: format!(
                    "kernel `{}` slot {index}: need {needed} B, buffer has {len_bytes} B",
                    self.kernel_name
                ),
            });
        }
        let align = std::mem::align_of::<T>();
        if !(ptr as usize).is_multiple_of(align) {
            return Err(BackendError::InvalidArgs {
                kernel: "CpuDispatchArgs::buffer_slice",
                reason: format!(
                    "kernel `{}` slot {index}: pointer {:p} not aligned to {align} B",
                    self.kernel_name, ptr
                ),
            });
        }
        // SAFETY: `ptr` points into a live `AlignedStorage` covering at least `needed` bytes,
        // `T: PodElement` has no invalid bit patterns, and alignment was checked above.
        #[allow(unsafe_code)]
        Ok(unsafe { std::slice::from_raw_parts(ptr.cast::<T>(), count) })
    }

    /// Returns a mutable typed slice covering the first `count` elements of buffer slot `index`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if the slot is missing, misaligned, or too small.
    #[allow(clippy::mut_from_ref)]
    pub fn buffer_mut_slice<T: PodElement>(&self, index: usize, count: usize) -> Result<&mut [T]> {
        let (ptr, len_bytes) = self.raw_buffer(index)?;
        if count == 0 {
            return Ok(&mut []);
        }
        let elem_size = std::mem::size_of::<T>();
        let needed = count
            .checked_mul(elem_size)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "CpuDispatchArgs::buffer_mut_slice",
                reason: "element byte length overflow".to_owned(),
            })?;
        if needed > len_bytes {
            return Err(BackendError::InvalidArgs {
                kernel: "CpuDispatchArgs::buffer_mut_slice",
                reason: format!(
                    "kernel `{}` slot {index}: need {needed} B, buffer has {len_bytes} B",
                    self.kernel_name
                ),
            });
        }
        let align = std::mem::align_of::<T>();
        if !(ptr as usize).is_multiple_of(align) {
            return Err(BackendError::InvalidArgs {
                kernel: "CpuDispatchArgs::buffer_mut_slice",
                reason: format!(
                    "kernel `{}` slot {index}: pointer {:p} not aligned to {align} B",
                    self.kernel_name, ptr
                ),
            });
        }
        // SAFETY: Output buffer slots are uniquely written by this single-dispatch kernel execution
        // under `CommandList` ordering; alignment and bounds were validated above.
        #[allow(unsafe_code)]
        Ok(unsafe { std::slice::from_raw_parts_mut(ptr.cast::<T>(), count) })
    }

    /// Returns an immutable byte slice over the entire buffer bound at `index`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if slot `index` is not a bound buffer.
    pub fn buffer_bytes(&self, index: usize) -> Result<&[u8]> {
        let (ptr, len_bytes) = self.raw_buffer(index)?;
        if len_bytes == 0 {
            return Ok(&[]);
        }
        // SAFETY: `ptr` covers `len_bytes` initialized bytes inside live `AlignedStorage`.
        #[allow(unsafe_code)]
        Ok(unsafe { std::slice::from_raw_parts(ptr, len_bytes) })
    }

    /// Returns a mutable byte slice over the entire buffer bound at `index`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if slot `index` is not a bound buffer.
    #[allow(clippy::mut_from_ref)]
    pub fn buffer_mut_bytes(&self, index: usize) -> Result<&mut [u8]> {
        let (ptr, len_bytes) = self.raw_buffer(index)?;
        if len_bytes == 0 {
            return Ok(&mut []);
        }
        // SAFETY: Output buffer slot is uniquely written during kernel execution.
        #[allow(unsafe_code)]
        Ok(unsafe { std::slice::from_raw_parts_mut(ptr, len_bytes) })
    }

    /// Reads an inline uniform value `T: Copy` previously bound with `set_bytes(index, &val)`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if slot `index` is missing or has mismatched byte
    /// size.
    pub fn bytes_as<T: Copy>(&self, index: usize) -> Result<T> {
        let raw: &[u8] = match self.args.get(index).and_then(Option::as_ref) {
            Some(BoundArg::InlineBytes { buf, len }) => &buf[..usize::from(*len)],
            Some(BoundArg::HeapBytes(b)) => b.as_slice(),
            Some(BoundArg::Buffer { .. }) => {
                return Err(BackendError::InvalidArgs {
                    kernel: "CpuDispatchArgs::bytes_as",
                    reason: format!(
                        "kernel `{}` slot {index} holds a buffer, expected inline bytes",
                        self.kernel_name
                    ),
                });
            }
            None => {
                return Err(BackendError::InvalidArgs {
                    kernel: "CpuDispatchArgs::bytes_as",
                    reason: format!(
                        "kernel `{}` missing inline uniform at slot {index}",
                        self.kernel_name
                    ),
                });
            }
        };
        let expected = std::mem::size_of::<T>();
        if raw.len() != expected {
            return Err(BackendError::InvalidArgs {
                kernel: "CpuDispatchArgs::bytes_as",
                reason: format!(
                    "kernel `{}` slot {index} uniform size mismatch: got {} B, expected \
                     {expected} B",
                    self.kernel_name,
                    raw.len()
                ),
            });
        }
        let mut out = std::mem::MaybeUninit::<T>::uninit();
        // SAFETY: `raw.len() == size_of::<T>()` and the bytes originated from a valid `T: Copy`
        // passed to `set_bytes`.
        #[allow(unsafe_code)]
        unsafe {
            std::ptr::copy_nonoverlapping(raw.as_ptr(), out.as_mut_ptr().cast::<u8>(), expected);
            Ok(out.assume_init())
        }
    }
}

/// Function object implementing one CPU kernel entry point.
type CpuKernelFn = dyn Fn(&CpuDispatchArgs<'_>) -> Result<()> + Send + Sync;

/// A compiled/registered CPU compute kernel entry point.
#[derive(Clone)]
pub struct CpuKernel {
    name: Arc<str>,
    func: Arc<CpuKernelFn>,
}

impl fmt::Debug for CpuKernel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CpuKernel")
            .field("name", &self.name)
            .finish()
    }
}

impl CpuKernel {
    /// Wraps a Rust function or closure as a named [`CpuKernel`].
    #[must_use]
    pub fn new(
        name: impl Into<Arc<str>>,
        func: impl Fn(&CpuDispatchArgs<'_>) -> Result<()> + Send + Sync + 'static,
    ) -> Self {
        Self {
            name: name.into(),
            func: Arc::new(func),
        }
    }

    /// Logical kernel name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    pub(crate) fn run(&self, args: &CpuDispatchArgs<'_>) -> Result<()> {
        (self.func)(args)
    }
}

/// Namespace-isolated library of named CPU kernels.
pub struct CpuLibrary {
    name: String,
    kernels: HashMap<String, CpuKernel>,
}

impl fmt::Debug for CpuLibrary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CpuLibrary")
            .field("name", &self.name)
            .field("kernel_count", &self.kernels.len())
            .finish()
    }
}

impl CpuLibrary {
    /// Starts constructing a new named [`CpuLibrary`].
    #[must_use]
    pub fn builder(name: impl Into<String>) -> CpuLibraryBuilder {
        CpuLibraryBuilder {
            name: name.into(),
            kernels: HashMap::new(),
        }
    }

    /// Logical library name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }
}

/// Builder for registering named [`CpuKernel`] entry points into a [`CpuLibrary`].
#[derive(Debug)]
pub struct CpuLibraryBuilder {
    name: String,
    kernels: HashMap<String, CpuKernel>,
}

impl CpuLibraryBuilder {
    /// Registers a kernel function under `name`.
    pub fn register(
        &mut self,
        name: impl Into<String>,
        func: impl Fn(&CpuDispatchArgs<'_>) -> Result<()> + Send + Sync + 'static,
    ) -> &mut Self {
        let key = name.into();
        let kernel = CpuKernel::new(Arc::<str>::from(key.as_str()), func);
        self.kernels.insert(key, kernel);
        self
    }

    /// Finalizes the [`CpuLibrary`].
    #[must_use]
    pub fn build(self) -> CpuLibrary {
        CpuLibrary {
            name: self.name,
            kernels: self.kernels,
        }
    }
}

impl KernelLibrary<CpuContext> for CpuLibrary {
    fn kernel(&self, name: &str) -> Result<CpuKernel> {
        self.kernels
            .get(name)
            .cloned()
            .ok_or_else(|| BackendError::Pipeline {
                name: format!("{}::{name}", self.name),
                reason: "kernel not registered in CpuLibrary".to_owned(),
            })
    }

    fn library_bytes(&self) -> usize {
        self.kernels.len() * std::mem::size_of::<CpuKernel>()
    }
}

/// Live residency handle retaining strong references to pinned CPU backing allocations.
pub struct CpuResidencySet {
    _storages: Vec<Arc<AlignedStorage>>,
    allocated_bytes: u64,
    buffer_count: usize,
}

impl fmt::Debug for CpuResidencySet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CpuResidencySet")
            .field("buffer_count", &self.buffer_count)
            .field("allocated_bytes", &self.allocated_bytes)
            .finish()
    }
}

impl ResidencySet for CpuResidencySet {
    fn allocated_bytes(&self) -> u64 {
        self.allocated_bytes
    }

    fn buffer_count(&self) -> usize {
        self.buffer_count
    }
}

/// High-performance multi-core SIMD/AMX CPU compute context implementing [`Backend`].
pub struct CpuContext {
    device_name: String,
    logical_cores: u32,
    recommended_working_set_bytes: u64,
    allocated: Arc<AtomicUsize>,
}

impl fmt::Debug for CpuContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CpuContext")
            .field("device_name", &self.device_name)
            .field("logical_cores", &self.logical_cores)
            .field("allocated_bytes", &self.allocated.load(Ordering::Relaxed))
            .finish()
    }
}

impl CpuContext {
    /// Opens the host CPU compute context using all available hardware threads.
    #[must_use]
    pub fn new() -> Self {
        let logical_cores = std::thread::available_parallelism()
            .map(|n| u32::try_from(n.get()).unwrap_or(u32::MAX))
            .unwrap_or(1);
        let device_name = detect_cpu_brand_name();
        let recommended_working_set_bytes = detect_recommended_working_set_bytes();
        Self {
            device_name,
            logical_cores,
            recommended_working_set_bytes,
            allocated: Arc::new(AtomicUsize::new(0)),
        }
    }

    /// Number of logical CPU cores detected on this host.
    #[must_use]
    pub const fn logical_cores(&self) -> u32 {
        self.logical_cores
    }
}

impl Default for CpuContext {
    fn default() -> Self {
        Self::new()
    }
}

impl Backend for CpuContext {
    type Buffer = CpuBuffer;
    type View<'a> = CpuView<'a>;
    type Batch = CpuCommandBatch;
    type Kernel = CpuKernel;
    type Library = CpuLibrary;
    type Residency = CpuResidencySet;

    const NAME: &'static str = "CPU";

    fn open() -> Result<Self> {
        Ok(Self::new())
    }

    fn device_name(&self) -> &str {
        &self.device_name
    }

    fn caps(&self) -> DeviceCaps {
        DeviceCaps {
            kind: DeviceKind::Cpu,
            metal_tier: None,
            has_matrix_units: cfg!(all(target_os = "macos", feature = "accelerate")),
            has_native_bf16: false,
            is_wide_gpu: self.logical_cores >= 16,
            compute_units: self.logical_cores,
            compute_capability: None,
        }
    }

    fn current_allocated_bytes(&self) -> usize {
        self.allocated.load(Ordering::Relaxed)
    }

    fn recommended_max_working_set_bytes(&self) -> u64 {
        self.recommended_working_set_bytes
    }

    fn memory_telemetry(&self) -> Option<tensa_core::MemoryTelemetry> {
        sample_cpu_memory_telemetry(
            self.current_allocated_bytes() as u64,
            self.recommended_working_set_bytes,
        )
    }

    fn alloc_buffer(&self, len_bytes: usize, placement: Placement) -> Result<Self::Buffer> {
        let alloc_len = len_bytes.max(16);
        std::alloc::Layout::from_size_align(alloc_len, 256).map_err(|err| {
            BackendError::Allocation(format!(
                "invalid CPU buffer layout ({alloc_len} bytes): {err}"
            ))
        })?;
        let policy = tensa_core::MemoryPolicy::default();
        if (len_bytes as u64) >= policy.large_alloc_guard_bytes
            && let Some(telemetry) = self.memory_telemetry()
        {
            policy.check_alloc(&telemetry, len_bytes as u64, 0, "CpuContext::alloc_buffer")?;
        }
        CpuBuffer::alloc(len_bytes, placement, false, Arc::clone(&self.allocated))
    }

    fn alloc_zeroed_buffer(&self, len_bytes: usize, placement: Placement) -> Result<Self::Buffer> {
        let alloc_len = len_bytes.max(16);
        std::alloc::Layout::from_size_align(alloc_len, 256).map_err(|err| {
            BackendError::Allocation(format!(
                "invalid CPU buffer layout ({alloc_len} bytes): {err}"
            ))
        })?;
        let policy = tensa_core::MemoryPolicy::default();
        if (len_bytes as u64) >= policy.large_alloc_guard_bytes
            && let Some(telemetry) = self.memory_telemetry()
        {
            policy.check_alloc(
                &telemetry,
                len_bytes as u64,
                0,
                "CpuContext::alloc_zeroed_buffer",
            )?;
        }
        CpuBuffer::alloc(len_bytes, placement, true, Arc::clone(&self.allocated))
    }

    fn buffer_from_slice<T: Copy>(&self, data: &[T]) -> Result<Self::Buffer> {
        CpuBuffer::from_slice(data, Placement::Host, Arc::clone(&self.allocated))
    }

    fn device_buffer_from_slice<T: Copy>(&self, data: &[T]) -> Result<Self::Buffer> {
        CpuBuffer::from_slice(data, Placement::Device, Arc::clone(&self.allocated))
    }

    fn write_device_slice<T: Copy>(&self, buf: &mut Self::Buffer, data: &[T]) -> Result<()> {
        let byte_len = std::mem::size_of_val(data);
        if byte_len > buf.len_bytes() {
            return Err(BackendError::InvalidArgs {
                kernel: "CpuContext::write_device_slice",
                reason: format!(
                    "write of {byte_len} bytes exceeds buffer length {}",
                    buf.len_bytes()
                ),
            });
        }
        if byte_len > 0 {
            let dst = buf.raw_bytes_mut();
            // SAFETY: `byte_len <= dst.len()` and `data` does not overlap `buf`.
            #[allow(unsafe_code)]
            unsafe {
                std::ptr::copy_nonoverlapping(
                    data.as_ptr().cast::<u8>(),
                    dst.as_mut_ptr(),
                    byte_len,
                );
            }
        }
        Ok(())
    }

    fn write_device_bytes_at(
        &self,
        buf: &mut Self::Buffer,
        byte_offset: usize,
        data: &[u8],
    ) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        let end = byte_offset
            .checked_add(data.len())
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "CpuContext::write_device_bytes_at",
                reason: "byte range overflow".to_owned(),
            })?;
        let bytes = buf.raw_bytes_mut();
        let cap = bytes.len();
        let dst = bytes
            .get_mut(byte_offset..end)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "CpuContext::write_device_bytes_at",
                reason: format!("range {byte_offset}..{end} exceeds buffer capacity {cap}"),
            })?;
        dst.copy_from_slice(data);
        Ok(())
    }

    fn read_device_bytes_at(
        &self,
        buf: &Self::Buffer,
        byte_offset: usize,
        dst: &mut [u8],
    ) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        let end = byte_offset
            .checked_add(dst.len())
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "CpuContext::read_device_bytes_at",
                reason: "byte range overflow".to_owned(),
            })?;
        let bytes = buf.raw_bytes();
        let src = bytes
            .get(byte_offset..end)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "CpuContext::read_device_bytes_at",
                reason: format!(
                    "range {byte_offset}..{end} exceeds buffer capacity {}",
                    bytes.len()
                ),
            })?;
        tensa_core::record_d2h_sync(dst.len(), "CpuContext::read_device_bytes_at")?;
        dst.copy_from_slice(src);
        Ok(())
    }

    fn alloc_filled_u32_buffer(
        &self,
        count: usize,
        value: u32,
        placement: Placement,
    ) -> Result<Self::Buffer> {
        let data = vec![value; count];
        CpuBuffer::from_slice(&data, placement, Arc::clone(&self.allocated))
    }

    fn zero_buffer(&self, buf: &mut Self::Buffer) -> Result<()> {
        buf.raw_bytes_mut().fill(0);
        Ok(())
    }

    fn fill_u32_buffer(&self, buf: &mut Self::Buffer, value: u32) -> Result<()> {
        let pattern = value.to_ne_bytes();
        let bytes = buf.raw_bytes_mut();
        for chunk in bytes.as_chunks_mut::<4>().0 {
            chunk.copy_from_slice(&pattern);
        }
        Ok(())
    }

    fn begin(&self, _opts: BatchOptions) -> Result<Self::Batch> {
        Ok(CpuCommandBatch::new())
    }

    fn wire_buffers(&self, buffers: &[&Self::Buffer]) -> Result<Self::Residency> {
        let mut storages = Vec::with_capacity(buffers.len());
        let mut allocated_bytes: u64 = 0;
        for buf in buffers {
            storages.push(Arc::clone(buf.storage()));
            allocated_bytes = allocated_bytes.saturating_add(buf.storage().capacity() as u64);
        }
        Ok(CpuResidencySet {
            _storages: storages,
            allocated_bytes,
            buffer_count: buffers.len(),
        })
    }

    fn reborrow<'short, 'long: 'short>(view: Self::View<'long>) -> Self::View<'short> {
        view.reborrow()
    }
}

#[cfg(target_os = "macos")]
mod macos_sysctl {
    use std::ffi::{CStr, c_char, c_int, c_void};

    #[allow(unsafe_code)]
    unsafe extern "C" {
        fn sysctlbyname(
            name: *const c_char,
            oldp: *mut c_void,
            oldlenp: *mut usize,
            newp: *const c_void,
            newlen: usize,
        ) -> c_int;
    }

    pub(super) fn read_string(name: &CStr) -> Option<String> {
        let mut len: usize = 0;
        // SAFETY: Querying required byte length with null `oldp` and valid NUL-terminated `name`.
        #[allow(unsafe_code)]
        let rc = unsafe {
            sysctlbyname(
                name.as_ptr(),
                std::ptr::null_mut(),
                &raw mut len,
                std::ptr::null(),
                0,
            )
        };
        if rc != 0 || len == 0 || len > 512 {
            return None;
        }
        let mut buf = vec![0_u8; len];
        // SAFETY: `buf` has capacity `len` and receives the sysctl string value.
        #[allow(unsafe_code)]
        let rc2 = unsafe {
            sysctlbyname(
                name.as_ptr(),
                buf.as_mut_ptr().cast::<c_void>(),
                &raw mut len,
                std::ptr::null(),
                0,
            )
        };
        if rc2 != 0 {
            return None;
        }
        let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        let s = String::from_utf8_lossy(&buf[..end]).trim().to_owned();
        (!s.is_empty()).then_some(s)
    }

    pub(super) fn read_u32(name: &CStr) -> Option<u32> {
        let mut val: u32 = 0;
        let mut len = std::mem::size_of::<u32>();
        // SAFETY: `val` is a valid 4-byte aligned destination for a u32 sysctl value.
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

    pub(super) fn read_u64(name: &CStr) -> Option<u64> {
        let mut val: u64 = 0;
        let mut len = std::mem::size_of::<u64>();
        // SAFETY: `val` is a valid 8-byte aligned destination for a u64 sysctl value.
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
}

#[cfg(target_os = "macos")]
pub(crate) fn detect_macos_pcore_count() -> Option<usize> {
    macos_sysctl::read_u32(c"hw.perflevel0.physicalcpu").map(|v| v as usize)
}

fn detect_cpu_brand_name() -> String {
    #[cfg(target_os = "macos")]
    {
        if let Some(s) = macos_sysctl::read_string(c"machdep.cpu.brand_string") {
            return s;
        }
    }
    #[cfg(target_os = "linux")]
    {
        #[allow(clippy::disallowed_methods)]
        if let Ok(cpuinfo) = std::fs::read_to_string("/proc/cpuinfo") {
            for line in cpuinfo.lines() {
                if let Some(rest) = line.strip_prefix("model name")
                    && let Some((_, val)) = rest.split_once(':')
                {
                    let trimmed = val.trim();
                    if !trimmed.is_empty() {
                        return trimmed.to_owned();
                    }
                }
            }
        }
    }
    format!("CPU ({})", std::env::consts::ARCH)
}

fn detect_recommended_working_set_bytes() -> u64 {
    #[cfg(target_os = "macos")]
    {
        if let Some(total) = macos_sysctl::read_u64(c"hw.memsize") {
            // Recommend 75% of physical RAM for CPU training working sets.
            return total.saturating_mul(3) / 4;
        }
    }
    #[cfg(target_os = "linux")]
    {
        #[allow(clippy::disallowed_methods)]
        if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
            for line in meminfo.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:")
                    && let Some(kb_str) = rest.split_whitespace().next()
                    && let Ok(kb) = kb_str.parse::<u64>()
                {
                    return kb.saturating_mul(1024).saturating_mul(3) / 4;
                }
            }
        }
    }
    16_u64 * 1024 * 1024 * 1024
}

fn sample_cpu_memory_telemetry(
    device_allocated_bytes: u64,
    recommended_working_set_bytes: u64,
) -> Option<tensa_core::MemoryTelemetry> {
    #[cfg(target_os = "macos")]
    {
        const HOST_VM_INFO64: std::ffi::c_int = 4;
        const HOST_VM_INFO64_REV1_COUNT: u32 = 38;
        const HOST_VM_INFO64_REV2_COUNT: u32 = 40;
        const KERN_SUCCESS: std::ffi::c_int = 0;

        #[repr(C)]
        #[derive(Default)]
        struct VmStat64Rev2 {
            free_count: u32,
            active_count: u32,
            inactive_count: u32,
            wire_count: u32,
            _counters: [u64; 9],
            purgeable_count: u32,
            speculative_count: u32,
            _comp_counters: [u64; 4],
            compressor_page_count: u32,
            throttled_count: u32,
            external_page_count: u32,
            internal_page_count: u32,
            total_uncompressed_pages_in_compressor: u64,
            swapped_count: u64,
        }
        const _: () = assert!(
            std::mem::size_of::<VmStat64Rev2>()
                == (HOST_VM_INFO64_REV2_COUNT as usize) * std::mem::size_of::<u32>()
        );
        #[allow(unsafe_code)]
        unsafe extern "C" {
            fn mach_host_self() -> u32;
            fn host_statistics64(
                host_priv: u32,
                flavor: std::ffi::c_int,
                host_info64_out: *mut std::ffi::c_int,
                host_info64_out_cnt: *mut u32,
            ) -> std::ffi::c_int;
        }
        let total_bytes = macos_sysctl::read_u64(c"hw.memsize")?;
        let page_size = macos_sysctl::read_u64(c"hw.pagesize")
            .or_else(|| macos_sysctl::read_u32(c"hw.pagesize").map(u64::from))
            .filter(|&v| v >= 4096)
            .unwrap_or(16_384);
        let mut stat = VmStat64Rev2::default();
        let mut count = HOST_VM_INFO64_REV2_COUNT;
        // SAFETY: `stat` matches `HOST_VM_INFO64_REV2_COUNT` (40 32-bit words).
        #[allow(unsafe_code)]
        let rc = unsafe {
            host_statistics64(
                mach_host_self(),
                HOST_VM_INFO64,
                (&raw mut stat).cast::<std::ffi::c_int>(),
                &raw mut count,
            )
        };
        if rc != KERN_SUCCESS || count < HOST_VM_INFO64_REV1_COUNT {
            return None;
        }
        let pressure = tensa_core::MemoryPressure::from_macos_level(
            macos_sysctl::read_u32(c"kern.memorystatus_vm_pressure_level").unwrap_or(1),
        );
        let swapped_pages = if count >= HOST_VM_INFO64_REV2_COUNT {
            stat.swapped_count
        } else {
            0
        };
        let wired_bytes = u64::from(stat.wire_count).saturating_mul(page_size);
        let mut counters = tensa_core::MacosVmCounters::new(total_bytes);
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
        counters.memorystatus_level_pct = macos_sysctl::read_u32(c"kern.memorystatus_level");
        counters.pressure = pressure;
        Some(tensa_core::MemoryTelemetry {
            total_bytes,
            available_bytes: counters.estimate_available_bytes(),
            wired_bytes,
            wired_limit_bytes: 0,
            device_allocated_bytes,
            recommended_working_set_bytes,
            pressure,
            unified_memory: false,
        })
    }
    #[cfg(target_os = "linux")]
    {
        #[allow(clippy::disallowed_methods)]
        let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
        let mut total_kb = None;
        let mut avail_kb = None;
        for line in meminfo.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                total_kb = rest.split_whitespace().next()?.parse::<u64>().ok();
            } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
                avail_kb = rest.split_whitespace().next()?.parse::<u64>().ok();
            }
        }
        let total_bytes = total_kb?.saturating_mul(1024);
        let available_bytes = avail_kb?.saturating_mul(1024);
        Some(tensa_core::MemoryTelemetry {
            total_bytes,
            available_bytes,
            wired_bytes: 0,
            wired_limit_bytes: 0,
            device_allocated_bytes,
            recommended_working_set_bytes,
            pressure: tensa_core::MemoryPressure::Normal,
            unified_memory: false,
        })
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        let _ = (device_allocated_bytes, recommended_working_set_bytes);
        None
    }
}

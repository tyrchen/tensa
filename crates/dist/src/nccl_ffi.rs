//! Isolated `unsafe` dynamic loader for NVIDIA NCCL (`libnccl.so.2`) via `libloading`
//! (`clade:DES-545` §5.3, `clade:PLAN-125` PR-8.1).
//!
//! Zero compile-time link dependency on `libnccl`: macOS, CPU-only, and single-GPU builds compile
//! cleanly without NCCL installed, while Linux multi-GPU hosts dynamically resolve
//! `NCCL_LIB_PATH` / `libnccl.so.2` / `libnccl.so` at runtime.

#![allow(unsafe_code)]

use std::{
    ffi::{CStr, c_char, c_int, c_void},
    fmt,
    sync::{Arc, Mutex},
};

use libloading::Library;
use serde::{Deserialize, Serialize, de};

use crate::error::{DistError, Result};

/// Opaque 128-byte NCCL bootstrap rendezvous ID (`ncclUniqueId`).
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct NcclUniqueId {
    /// Raw 128-byte opaque payload shared out-of-band (env/file/TCP) across ranks.
    pub internal: [u8; 128],
}

impl Default for NcclUniqueId {
    fn default() -> Self {
        Self { internal: [0; 128] }
    }
}

impl fmt::Debug for NcclUniqueId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NcclUniqueId")
            .field(
                "prefix_hex",
                &format!(
                    "{:02x}{:02x}{:02x}{:02x}..",
                    self.internal[0], self.internal[1], self.internal[2], self.internal[3]
                ),
            )
            .finish()
    }
}

impl Serialize for NcclUniqueId {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_bytes(&self.internal)
    }
}

impl<'de> Deserialize<'de> for NcclUniqueId {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        struct IdVisitor;

        impl<'de> de::Visitor<'de> for IdVisitor {
            type Value = NcclUniqueId;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("exactly 128 bytes for NcclUniqueId")
            }

            fn visit_bytes<E: de::Error>(self, v: &[u8]) -> std::result::Result<Self::Value, E> {
                if v.len() != 128 {
                    return Err(E::invalid_length(v.len(), &self));
                }
                let mut internal = [0_u8; 128];
                internal.copy_from_slice(v);
                Ok(NcclUniqueId { internal })
            }

            fn visit_seq<A: de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut internal = [0_u8; 128];
                for (i, slot) in internal.iter_mut().enumerate() {
                    let Some(b) = seq.next_element::<u8>()? else {
                        return Err(de::Error::invalid_length(i, &self));
                    };
                    *slot = b;
                }
                if seq.next_element::<de::IgnoredAny>()?.is_some() {
                    return Err(de::Error::invalid_length(129, &self));
                }
                Ok(NcclUniqueId { internal })
            }
        }

        deserializer.deserialize_bytes(IdVisitor)
    }
}

/// NCCL `ncclDataType_t` numeric discriminants (ABI-stable across NCCL 2.x).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NcclDataType {
    /// 32-bit IEEE float (`ncclFloat32`).
    Float32 = 7,
    /// 16-bit IEEE float (`ncclFloat16`).
    Float16 = 6,
    /// 16-bit Brain float (`ncclBfloat16`).
    Bfloat16 = 9,
}

/// NCCL `ncclRedOp_t` numeric discriminants (ABI-stable across NCCL 2.x).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NcclRedOp {
    /// Sum across ranks (`ncclSum`).
    Sum = 0,
    /// Elementwise product (`ncclProd`).
    Prod = 1,
    /// Elementwise maximum (`ncclMax`).
    Max = 2,
    /// Elementwise minimum (`ncclMin`).
    Min = 3,
    /// Pre-divided average (`ncclAvg`, NCCL >= 2.10).
    Avg = 4,
}

type NcclCommRaw = *mut c_void;
type CudaStreamRaw = *mut c_void;

type FnGetUniqueId = unsafe extern "C" fn(*mut NcclUniqueId) -> c_int;
type FnCommInitRank = unsafe extern "C" fn(*mut NcclCommRaw, c_int, NcclUniqueId, c_int) -> c_int;
type FnCommDestroy = unsafe extern "C" fn(NcclCommRaw) -> c_int;
type FnAllReduce = unsafe extern "C" fn(
    *const c_void,
    *mut c_void,
    usize,
    c_int,
    c_int,
    NcclCommRaw,
    CudaStreamRaw,
) -> c_int;
type FnBroadcast = unsafe extern "C" fn(
    *const c_void,
    *mut c_void,
    usize,
    c_int,
    c_int,
    NcclCommRaw,
    CudaStreamRaw,
) -> c_int;
type FnReduceScatter = unsafe extern "C" fn(
    *const c_void,
    *mut c_void,
    usize,
    c_int,
    c_int,
    NcclCommRaw,
    CudaStreamRaw,
) -> c_int;
type FnAllGather = unsafe extern "C" fn(
    *const c_void,
    *mut c_void,
    usize,
    c_int,
    NcclCommRaw,
    CudaStreamRaw,
) -> c_int;
type FnGroupStart = unsafe extern "C" fn() -> c_int;
type FnGroupEnd = unsafe extern "C" fn() -> c_int;
type FnGetErrorString = unsafe extern "C" fn(c_int) -> *const c_char;

/// Dynamically loaded `libnccl.so.2` symbol table.
pub struct NcclLibrary {
    _lib: Library,
    get_unique_id: FnGetUniqueId,
    comm_init_rank: FnCommInitRank,
    comm_destroy: FnCommDestroy,
    all_reduce: FnAllReduce,
    broadcast: FnBroadcast,
    reduce_scatter: FnReduceScatter,
    all_gather: FnAllGather,
    group_start: FnGroupStart,
    group_end: FnGroupEnd,
    get_error_string: FnGetErrorString,
}

// SAFETY: Resolved function pointers inside an immutable `dlopen`ed `Library` handle are safe to
// share across threads; per-communicator operations serialize inside `NcclComm`'s internal Mutex.
unsafe impl Send for NcclLibrary {}
unsafe impl Sync for NcclLibrary {}

impl fmt::Debug for NcclLibrary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NcclLibrary")
            .field("loaded", &true)
            .finish()
    }
}

impl NcclLibrary {
    /// Dynamically loads NCCL from `NCCL_LIB_PATH` (when set), otherwise `libnccl.so.2`,
    /// falling back to `libnccl.so`.
    ///
    /// # Errors
    /// Returns [`DistError::NcclUnavailable`] if NCCL is not installed or symbols are missing.
    pub fn load() -> Result<Arc<Self>> {
        // SAFETY: Loading standard system NCCL shared library and resolving documented C ABI
        // entry points; the `Library` handle is kept alive inside `Self` for the lifetime of all
        // extracted function pointers.
        unsafe {
            let mut candidates: Vec<String> = Vec::with_capacity(3);
            if let Ok(custom) = std::env::var("NCCL_LIB_PATH")
                && !custom.trim().is_empty()
            {
                candidates.push(custom.trim().to_owned());
            }
            candidates.push("libnccl.so.2".to_owned());
            candidates.push("libnccl.so".to_owned());

            let mut loaded_lib: Option<Library> = None;
            let mut last_err = String::new();
            for cand in &candidates {
                match Library::new(cand) {
                    Ok(lib) => {
                        loaded_lib = Some(lib);
                        break;
                    }
                    Err(e) => {
                        last_err = format!("{cand}: {e}");
                    }
                }
            }
            let lib = loaded_lib.ok_or_else(|| {
                DistError::NcclUnavailable(format!("failed to dlopen NCCL ({last_err})"))
            })?;

            macro_rules! load_sym {
                ($name:literal, $ty:ty) => {{
                    let sym: libloading::Symbol<'_, $ty> = lib.get($name).map_err(|e| {
                        DistError::NcclUnavailable(format!(
                            "missing NCCL symbol {}: {e}",
                            String::from_utf8_lossy($name)
                        ))
                    })?;
                    *sym
                }};
            }

            let get_unique_id = load_sym!(b"ncclGetUniqueId\0", FnGetUniqueId);
            let comm_init_rank = load_sym!(b"ncclCommInitRank\0", FnCommInitRank);
            let comm_destroy = load_sym!(b"ncclCommDestroy\0", FnCommDestroy);
            let all_reduce = load_sym!(b"ncclAllReduce\0", FnAllReduce);
            let broadcast = load_sym!(b"ncclBroadcast\0", FnBroadcast);
            let reduce_scatter = load_sym!(b"ncclReduceScatter\0", FnReduceScatter);
            let all_gather = load_sym!(b"ncclAllGather\0", FnAllGather);
            let group_start = load_sym!(b"ncclGroupStart\0", FnGroupStart);
            let group_end = load_sym!(b"ncclGroupEnd\0", FnGroupEnd);
            let get_error_string = load_sym!(b"ncclGetErrorString\0", FnGetErrorString);

            Ok(Arc::new(Self {
                _lib: lib,
                get_unique_id,
                comm_init_rank,
                comm_destroy,
                all_reduce,
                broadcast,
                reduce_scatter,
                all_gather,
                group_start,
                group_end,
                get_error_string,
            }))
        }
    }

    fn check(&self, code: c_int) -> Result<()> {
        if code == 0 {
            return Ok(());
        }
        // SAFETY: `ncclGetErrorString` returns a static NUL-terminated ASCII C string for any code.
        let message = unsafe {
            let ptr = (self.get_error_string)(code);
            if ptr.is_null() {
                format!("unknown nccl error {code}")
            } else {
                CStr::from_ptr(ptr).to_string_lossy().into_owned()
            }
        };
        Err(DistError::NcclError { code, message })
    }

    /// Generates a fresh [`NcclUniqueId`] on rank 0 for out-of-band rendezvous.
    ///
    /// # Errors
    /// Propagates NCCL status errors.
    pub fn get_unique_id(&self) -> Result<NcclUniqueId> {
        let mut id = NcclUniqueId::default();
        // SAFETY: `id` points to a valid 128-byte `ncclUniqueId` struct.
        let code = unsafe { (self.get_unique_id)(&mut id) };
        self.check(code)?;
        Ok(id)
    }

    /// Starts an NCCL group call batch (`ncclGroupStart`).
    ///
    /// # Errors
    /// Propagates NCCL status errors.
    pub fn group_start(&self) -> Result<()> {
        // SAFETY: Standard NCCL group start call.
        let code = unsafe { (self.group_start)() };
        self.check(code)
    }

    /// Ends an NCCL group call batch (`ncclGroupEnd`).
    ///
    /// # Errors
    /// Propagates NCCL status errors.
    pub fn group_end(&self) -> Result<()> {
        // SAFETY: Standard NCCL group end call.
        let code = unsafe { (self.group_end)() };
        self.check(code)
    }
}

/// Safe, mutex-serialized RAII wrapper around an initialized `ncclComm_t` communicator.
///
/// NVIDIA NCCL communicators are not thread-safe for concurrent calls; all operations serialize
/// through an internal [`Mutex`] guarding the raw handle so `NcclComm: Send + Sync` is sound.
pub struct NcclComm {
    lib: Arc<NcclLibrary>,
    raw: Mutex<NcclCommRaw>,
    rank: usize,
    world_size: usize,
}

// SAFETY: Every access to `raw` (`ncclComm_t`) is strictly serialized by `Mutex<NcclCommRaw>`,
// preventing concurrent multi-thread calls on the same NCCL communicator.
unsafe impl Send for NcclComm {}
unsafe impl Sync for NcclComm {}

impl fmt::Debug for NcclComm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NcclComm")
            .field("rank", &self.rank)
            .field("world_size", &self.world_size)
            .finish()
    }
}

impl NcclComm {
    /// Initializes an NCCL communicator for `rank` within `world_size` using `unique_id`.
    ///
    /// # Errors
    /// Propagates validation or NCCL initialization errors.
    pub fn init_rank(
        lib: Arc<NcclLibrary>,
        world_size: usize,
        unique_id: NcclUniqueId,
        rank: usize,
    ) -> Result<Self> {
        if world_size == 0 || rank >= world_size {
            return Err(DistError::InvalidConfig(format!(
                "invalid rank={rank} for world_size={world_size}"
            )));
        }
        let nranks = c_int::try_from(world_size)
            .map_err(|_| DistError::InvalidConfig("world_size overflows c_int".to_owned()))?;
        let r = c_int::try_from(rank)
            .map_err(|_| DistError::InvalidConfig("rank overflows c_int".to_owned()))?;
        let mut raw: NcclCommRaw = std::ptr::null_mut();
        // SAFETY: `raw` is a valid out-pointer and `unique_id` is a valid `ncclUniqueId`.
        let code = unsafe { (lib.comm_init_rank)(&mut raw, nranks, unique_id, r) };
        lib.check(code)?;
        if raw.is_null() {
            return Err(DistError::NcclUnavailable(
                "ncclCommInitRank returned null communicator".to_owned(),
            ));
        }
        Ok(Self {
            lib,
            raw: Mutex::new(raw),
            rank,
            world_size,
        })
    }

    /// Rank of this communicator (`0..world_size`).
    #[must_use]
    pub const fn rank(&self) -> usize {
        self.rank
    }

    /// Total number of ranks in this communicator.
    #[must_use]
    pub const fn world_size(&self) -> usize {
        self.world_size
    }

    /// Enqueues an asynchronous `ncclAllReduce` on `cuda_stream`.
    ///
    /// # Safety
    /// `send_ptr` and `recv_ptr` must be valid device pointers of at least `count` elements of
    /// `dtype` belonging to the active CUDA context for this rank, and `cuda_stream` must be a
    /// valid `CUstream` (or null for default stream).
    ///
    /// # Errors
    /// Propagates NCCL status errors.
    pub unsafe fn all_reduce_raw(
        &self,
        send_ptr: *const c_void,
        recv_ptr: *mut c_void,
        count: usize,
        dtype: NcclDataType,
        op: NcclRedOp,
        cuda_stream: *mut c_void,
    ) -> Result<()> {
        let guard = self
            .raw
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.is_null() {
            return Err(DistError::NcclUnavailable(
                "NCCL communicator already destroyed".to_owned(),
            ));
        }
        // SAFETY: Mutex guarantees exclusive communicator access; caller guarantees device
        // ptrs/stream.
        let code = unsafe {
            (self.lib.all_reduce)(
                send_ptr,
                recv_ptr,
                count,
                dtype as c_int,
                op as c_int,
                *guard,
                cuda_stream,
            )
        };
        self.lib.check(code)
    }

    /// Enqueues an asynchronous `ncclBroadcast` from `root` on `cuda_stream`.
    ///
    /// # Safety
    /// Device pointers and stream must be valid for `count` elements of `dtype`.
    ///
    /// # Errors
    /// Propagates validation or NCCL status errors.
    pub unsafe fn broadcast_raw(
        &self,
        send_ptr: *const c_void,
        recv_ptr: *mut c_void,
        count: usize,
        dtype: NcclDataType,
        root: usize,
        cuda_stream: *mut c_void,
    ) -> Result<()> {
        if root >= self.world_size {
            return Err(DistError::InvalidConfig(format!(
                "broadcast root {root} >= world_size {}",
                self.world_size
            )));
        }
        let root_i = c_int::try_from(root)
            .map_err(|_| DistError::InvalidConfig("root overflows c_int".to_owned()))?;
        let guard = self
            .raw
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.is_null() {
            return Err(DistError::NcclUnavailable(
                "NCCL communicator already destroyed".to_owned(),
            ));
        }
        // SAFETY: Mutex guarantees exclusive communicator access; caller guarantees device
        // ptrs/stream.
        let code = unsafe {
            (self.lib.broadcast)(
                send_ptr,
                recv_ptr,
                count,
                dtype as c_int,
                root_i,
                *guard,
                cuda_stream,
            )
        };
        self.lib.check(code)
    }

    /// Enqueues an asynchronous `ncclReduceScatter` (`recv_count` elements per rank).
    ///
    /// # Safety
    /// `send_ptr` must hold `recv_count * world_size` elements and `recv_ptr` must hold
    /// `recv_count` elements on device.
    ///
    /// # Errors
    /// Propagates NCCL status errors.
    pub unsafe fn reduce_scatter_raw(
        &self,
        send_ptr: *const c_void,
        recv_ptr: *mut c_void,
        recv_count: usize,
        dtype: NcclDataType,
        op: NcclRedOp,
        cuda_stream: *mut c_void,
    ) -> Result<()> {
        let guard = self
            .raw
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.is_null() {
            return Err(DistError::NcclUnavailable(
                "NCCL communicator already destroyed".to_owned(),
            ));
        }
        // SAFETY: Mutex guarantees exclusive communicator access; caller guarantees device
        // ptrs/stream.
        let code = unsafe {
            (self.lib.reduce_scatter)(
                send_ptr,
                recv_ptr,
                recv_count,
                dtype as c_int,
                op as c_int,
                *guard,
                cuda_stream,
            )
        };
        self.lib.check(code)
    }

    /// Enqueues an asynchronous `ncclAllGather` (`send_count` elements per rank).
    ///
    /// # Safety
    /// `send_ptr` must hold `send_count` elements and `recv_ptr` must hold
    /// `send_count * world_size` elements on device.
    ///
    /// # Errors
    /// Propagates NCCL status errors.
    pub unsafe fn all_gather_raw(
        &self,
        send_ptr: *const c_void,
        recv_ptr: *mut c_void,
        send_count: usize,
        dtype: NcclDataType,
        cuda_stream: *mut c_void,
    ) -> Result<()> {
        let guard = self
            .raw
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.is_null() {
            return Err(DistError::NcclUnavailable(
                "NCCL communicator already destroyed".to_owned(),
            ));
        }
        // SAFETY: Mutex guarantees exclusive communicator access; caller guarantees device
        // ptrs/stream.
        let code = unsafe {
            (self.lib.all_gather)(
                send_ptr,
                recv_ptr,
                send_count,
                dtype as c_int,
                *guard,
                cuda_stream,
            )
        };
        self.lib.check(code)
    }
}

impl Drop for NcclComm {
    fn drop(&mut self) {
        let mut guard = self
            .raw
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !guard.is_null() {
            // SAFETY: `*guard` was created by `ncclCommInitRank` and destroyed once under lock.
            let _ = unsafe { (self.lib.comm_destroy)(*guard) };
            *guard = std::ptr::null_mut();
        }
    }
}

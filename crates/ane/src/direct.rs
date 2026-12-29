//! Safe Rust bindings over direct `AppleNeuralEngine.framework` (`_ANEInMemoryModel`).
//!
//! Designed for handle-pinned multi-procedure resident inference (zero per-prompt
//! recompilation). Every handle/request/client type is `Send` and requires `&mut self`
//! for evaluation so one handle is never hit concurrently from multiple threads.

use std::{
    ffi::{CString, c_char, c_void},
    path::Path,
    ptr::NonNull,
};

use crate::mil::MilTextProgram;

unsafe extern "C" {
    fn tensa_direct_is_available() -> i32;
    fn tensa_direct_client_new(err_buf: *mut u8) -> *mut c_void;
    fn tensa_direct_client_free(ptr: *mut c_void);

    fn tensa_direct_surf_new(bytes: usize, err_buf: *mut u8) -> *mut c_void;
    fn tensa_direct_surf_write(ptr: *mut c_void, src: *const u8, len: usize) -> i32;
    fn tensa_direct_surf_read(ptr: *const c_void, dst: *mut u8, len: usize) -> i32;
    fn tensa_direct_surf_lock(ptr: *mut c_void, readonly: i32) -> *mut c_void;
    fn tensa_direct_surf_unlock(ptr: *mut c_void, readonly: i32);
    fn tensa_direct_surf_base_addr(ptr: *const c_void) -> usize;
    fn tensa_direct_surf_wrap_mtl_buffer(
        surf_ptr: *const c_void,
        mtl_device_ptr: *const c_void,
        err_buf: *mut u8,
    ) -> *mut c_void;
    fn tensa_direct_surf_free(ptr: *mut c_void);

    fn tensa_direct_model_try_load_cached(
        cache_dir: *const c_char,
        load_ms_out: *mut f64,
        err_buf: *mut u8,
    ) -> *mut c_void;
    fn tensa_direct_model_compile_and_load(
        cache_dir: *const c_char,
        mil_ptr: *const u8,
        mil_len: usize,
        weights_ptr: *const u8,
        weights_len: usize,
        compile_ms_out: *mut f64,
        load_ms_out: *mut f64,
        err_buf: *mut u8,
    ) -> *mut c_void;
    fn tensa_direct_model_free(ptr: *mut c_void);

    fn tensa_direct_req_map(
        model_ptr: *mut c_void,
        proc_idx: u32,
        in_surf_ptr: *mut c_void,
        out_surf_ptr: *mut c_void,
        err_buf: *mut u8,
    ) -> *mut c_void;
    fn tensa_direct_req_eval_direct(
        req_ptr: *mut c_void,
        client_ptr: *mut c_void,
        elapsed_ms_out: *mut f64,
        err_buf: *mut u8,
    ) -> i32;
    fn tensa_direct_req_eval_qos(
        req_ptr: *mut c_void,
        elapsed_ms_out: *mut f64,
        err_buf: *mut u8,
    ) -> i32;
    fn tensa_direct_req_free(ptr: *mut c_void);
}

fn decode_err(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

/// Metadata collected when opening a [`DirectModel`].
#[derive(Debug, Clone, Copy)]
pub struct DirectModelStats {
    /// Whether the compiled bundle was loaded from disk without recompiling.
    pub cached: bool,
    /// Time spent compiling (`0.0` on cache hit).
    pub compile_ms: f64,
    /// Time spent loading into ANE.
    pub load_ms: f64,
    /// Number of procedures in this handle.
    pub proc_count: usize,
    /// Size of `weights/w.bin` in bytes (`0` on cache hit unless passed).
    pub raw_weight_bytes: usize,
}

/// Dedicated per-thread `_ANEClient` connection for handle-pinned direct evaluation.
#[derive(Debug)]
pub struct DirectClient {
    handle: NonNull<c_void>,
}

// SAFETY: An exclusive `_ANEClient` may be moved to its owning worker thread.
unsafe impl Send for DirectClient {}

impl Drop for DirectClient {
    fn drop(&mut self) {
        // SAFETY: consumes exactly one retained client pointer.
        unsafe { tensa_direct_client_free(self.handle.as_ptr()) }
    }
}

impl DirectClient {
    /// Returns `true` when `AppleNeuralEngine.framework` private runtime classes are available on
    /// this host (`false` on Intel Macs or incompatible OS revisions without aborting).
    #[must_use]
    pub fn is_available() -> bool {
        // SAFETY: `tensa_direct_is_available` takes no pointers and initializes via
        // `dispatch_once`.
        unsafe { tensa_direct_is_available() == 1 }
    }

    /// Create a dedicated `_ANEClient` connection.
    /// # Errors
    /// Returns an error if `AppleNeuralEngine.framework` cannot be loaded.
    pub fn new() -> Result<Self, String> {
        let mut err = [0u8; 512];
        // SAFETY: `err` is valid for the duration of the call.
        let raw = unsafe { tensa_direct_client_new(err.as_mut_ptr()) };
        let handle = NonNull::new(raw).ok_or_else(|| decode_err(&err))?;
        Ok(Self { handle })
    }
}

/// 64-byte-aligned reusable `IOSurface` wrapped as `_ANEIOSurfaceObject`.
#[derive(Debug)]
pub struct DirectSurface {
    handle: NonNull<c_void>,
    elems_f16: usize,
}

// SAFETY: `IOSurface` handles can move between threads; writes/reads require `&mut`/`&self`.
unsafe impl Send for DirectSurface {}

impl Drop for DirectSurface {
    fn drop(&mut self) {
        // SAFETY: consumes exactly one retained surface wrapper.
        unsafe { tensa_direct_surf_free(self.handle.as_ptr()) }
    }
}

impl DirectSurface {
    /// Allocate a zero-copy `IOSurface` holding `elems_f16` IEEE binary16 values.
    /// # Errors
    /// Returns an error if `IOSurfaceCreate` fails.
    pub fn new_f16(elems_f16: usize) -> Result<Self, String> {
        let bytes = elems_f16
            .checked_mul(2)
            .ok_or_else(|| "IOSurface size overflow".to_string())?;
        let mut err = [0u8; 512];
        // SAFETY: `err` is valid for the duration of the call.
        let raw = unsafe { tensa_direct_surf_new(bytes, err.as_mut_ptr()) };
        let handle = NonNull::new(raw).ok_or_else(|| decode_err(&err))?;
        Ok(Self { handle, elems_f16 })
    }

    /// Number of FP16 elements backing this surface.
    #[must_use]
    pub fn len_f16(&self) -> usize {
        self.elems_f16
    }

    /// Logical byte length (`elems_f16 * 2`).
    #[must_use]
    pub fn len_bytes(&self) -> usize {
        self.elems_f16 * 2
    }

    /// Virtual address of the underlying page-aligned `IOSurface` backing memory.
    #[must_use]
    pub fn base_address(&self) -> usize {
        // SAFETY: `self.handle` is a live `DirectSurface` wrapper owning an `IOSurfaceRef`.
        unsafe { tensa_direct_surf_base_addr(self.handle.as_ptr()) }
    }

    /// Wrap this `IOSurface`'s exact backing pages as a zero-copy `MTLStorageModeShared`
    /// [`tensa_metal::MetalBuffer`] via `MTLDevice::newBufferWithBytesNoCopy:`.
    ///
    /// The returned `MetalBuffer` retains the underlying `IOSurfaceRef` in its Metal deallocator
    /// block, so both handles share the exact same physical memory and can be dropped in any order.
    ///
    /// # Errors
    /// Returns an error if Metal rejects the page-aligned zero-copy mapping or pointer identity
    /// verification fails.
    pub fn to_metal_buffer(
        &self,
        ctx: &tensa_metal::MetalContext,
    ) -> Result<tensa_metal::MetalBuffer, String> {
        let mut err = [0u8; 512];
        let dev_ptr: *const c_void = std::ptr::from_ref(ctx.device()).cast();
        // SAFETY: `self.handle` is a live `DirectSurface`, `dev_ptr` is a valid `id<MTLDevice>`,
        // and the returned `+1` retained `MTLBuffer` retains `IOSurfaceRef` in its deallocator.
        let raw_buf = unsafe {
            tensa_direct_surf_wrap_mtl_buffer(self.handle.as_ptr(), dev_ptr, err.as_mut_ptr())
        };
        if raw_buf.is_null() {
            return Err(decode_err(&err));
        }
        // SAFETY: `raw_buf` is a freshly retained `MTLStorageModeShared` `id<MTLBuffer>` created
        // on `ctx.device()` with `length >= self.len_bytes()`.
        let mtl = unsafe { ctx.wrap_raw_shared_buffer(raw_buf, self.len_bytes()) }
            .map_err(|e| e.to_string())?;
        let mtl_addr = mtl.contents_ptr().map_err(|e| e.to_string())?;
        let surf_addr = self.base_address();
        if mtl_addr != surf_addr {
            return Err(format!(
                "zero-copy pointer mismatch: MTLBuffer={mtl_addr:#x} vs IOSurface={surf_addr:#x}"
            ));
        }
        Ok(mtl)
    }

    /// Write raw FP16 bits into the surface.
    /// # Errors
    /// Returns an error on length mismatch or lock failure.
    pub fn write_f16(&mut self, src: &[u16]) -> Result<(), String> {
        if src.len() != self.elems_f16 {
            return Err(format!(
                "surface write mismatch: {} vs {}",
                src.len(),
                self.elems_f16
            ));
        }
        // SAFETY: `src` is valid for `src.len() * 2` bytes; no alignment requirement for `memcpy`.
        let ok = unsafe {
            tensa_direct_surf_write(self.handle.as_ptr(), src.as_ptr().cast(), src.len() * 2)
        };
        if ok != 1 {
            return Err("IOSurface write failed".into());
        }
        Ok(())
    }

    /// Read raw FP16 bits from the surface.
    /// # Errors
    /// Returns an error on length mismatch or lock failure.
    pub fn read_f16(&self, dst: &mut [u16]) -> Result<(), String> {
        if dst.len() != self.elems_f16 {
            return Err(format!(
                "surface read mismatch: {} vs {}",
                dst.len(),
                self.elems_f16
            ));
        }
        // SAFETY: `dst` is uniquely borrowed and valid for `dst.len() * 2` bytes.
        let ok = unsafe {
            tensa_direct_surf_read(self.handle.as_ptr(), dst.as_mut_ptr().cast(), dst.len() * 2)
        };
        if ok != 1 {
            return Err("IOSurface read failed".into());
        }
        Ok(())
    }

    /// Lock the `IOSurface` for direct zero-copy FP16 writes (panic-safe unlock via RAII).
    /// # Errors
    /// Returns an error if locking the `IOSurface` fails or the base pointer is misaligned.
    pub fn with_write_f16<R>(&mut self, f: impl FnOnce(&mut [u16]) -> R) -> Result<R, String> {
        struct UnlockGuard {
            ptr: *mut c_void,
            readonly: i32,
        }
        impl Drop for UnlockGuard {
            fn drop(&mut self) {
                // SAFETY: matches the preceding successful `tensa_direct_surf_lock`.
                unsafe { tensa_direct_surf_unlock(self.ptr, self.readonly) }
            }
        }
        // SAFETY: exclusive `&mut self` guarantees no concurrent access to this `IOSurface`.
        let base = unsafe { tensa_direct_surf_lock(self.handle.as_ptr(), 0) };
        if base.is_null() {
            return Err("IOSurface write lock failed".into());
        }
        let _guard = UnlockGuard {
            ptr: self.handle.as_ptr(),
            readonly: 0,
        };
        if !base.cast::<u16>().is_aligned() {
            return Err("IOSurface base address is not 2-byte aligned".into());
        }
        // SAFETY: `IOSurface` is locked exclusively for `elems_f16 * 2` initialized bytes.
        let slice = unsafe { std::slice::from_raw_parts_mut(base.cast::<u16>(), self.elems_f16) };
        Ok(f(slice))
    }

    /// Lock the `IOSurface` for direct zero-copy read-only FP16 access (panic-safe unlock via
    /// RAII). # Errors
    /// Returns an error if locking the `IOSurface` fails or the base pointer is misaligned.
    pub fn with_read_f16<R>(&self, f: impl FnOnce(&[u16]) -> R) -> Result<R, String> {
        struct UnlockGuard {
            ptr: *mut c_void,
            readonly: i32,
        }
        impl Drop for UnlockGuard {
            fn drop(&mut self) {
                // SAFETY: matches the preceding successful `tensa_direct_surf_lock`.
                unsafe { tensa_direct_surf_unlock(self.ptr, self.readonly) }
            }
        }
        // SAFETY: shared `&self` with read-only `IOSurfaceLock` prevents mutation.
        let base = unsafe { tensa_direct_surf_lock(self.handle.as_ptr(), 1) };
        if base.is_null() {
            return Err("IOSurface read lock failed".into());
        }
        let _guard = UnlockGuard {
            ptr: self.handle.as_ptr(),
            readonly: 1,
        };
        if !base.cast::<u16>().is_aligned() {
            return Err("IOSurface base address is not 2-byte aligned".into());
        }
        // SAFETY: `IOSurface` is locked read-only for `elems_f16 * 2` initialized bytes.
        let slice = unsafe { std::slice::from_raw_parts(base.cast::<u16>(), self.elems_f16) };
        Ok(f(slice))
    }
}

/// Zero-copy shared `IOSurface` + `MTLBuffer` pair for direct Metal GPU ↔ `_ANEInMemoryModel`
/// memory sharing without CPU `memcpy`.
///
/// Both [`Self::surface`] (mapped into ANE via `_ANEIOSurfaceObject`) and [`Self::metal_view`]
/// (bound to Metal shaders via `newBufferWithBytesNoCopy:`) point to the exact same page-aligned
/// physical pages. Callers synchronize GPU and ANE phases explicitly (`commit_and_wait` / disjoint
/// ping-pong slots).
#[derive(Debug)]
pub struct DirectZeroCopySurface {
    surface: DirectSurface,
    metal: tensa_metal::MetalBuffer,
}

impl DirectZeroCopySurface {
    /// Allocate a page-aligned `IOSurface` of `elems_f16` FP16 elements and alias its exact memory
    /// into a zero-copy `MTLStorageModeShared` [`tensa_metal::MetalBuffer`].
    ///
    /// # Errors
    /// Returns an error if `IOSurfaceCreate` or `newBufferWithBytesNoCopy:` fails.
    pub fn new_f16(ctx: &tensa_metal::MetalContext, elems_f16: usize) -> Result<Self, String> {
        let surface = DirectSurface::new_f16(elems_f16)?;
        let metal = surface.to_metal_buffer(ctx)?;
        Ok(Self { surface, metal })
    }

    /// Virtual address shared by both `IOSurface` and `MTLBuffer`.
    #[must_use]
    pub fn base_address(&self) -> usize {
        self.surface.base_address()
    }

    /// Number of FP16 elements backing this shared buffer.
    #[must_use]
    pub fn len_f16(&self) -> usize {
        self.surface.len_f16()
    }

    /// Underlying ANE [`DirectSurface`] for [`DirectModel::map_proc`].
    #[must_use]
    pub fn surface(&self) -> &DirectSurface {
        &self.surface
    }

    /// Zero-copy [`tensa_metal::MetalBuffer`] aliasing the exact same backing pages.
    #[must_use]
    pub fn metal_buffer(&self) -> &tensa_metal::MetalBuffer {
        &self.metal
    }

    /// Metal [`tensa_metal::BufferView`] for binding directly to Metal compute encoders.
    #[must_use]
    pub fn metal_view(&self) -> tensa_metal::BufferView<'_> {
        use tensa_core::DeviceBuffer as _;
        self.metal.view()
    }
}

/// Resident multi-procedure `_ANEInMemoryModel` handle.
#[derive(Debug)]
pub struct DirectModel {
    handle: NonNull<c_void>,
    stats: DirectModelStats,
}

// SAFETY: Ownership may transfer to one dedicated worker thread; never share concurrently.
unsafe impl Send for DirectModel {}

impl Drop for DirectModel {
    fn drop(&mut self) {
        // SAFETY: consumes exactly one retained model handle and unloads it cleanly.
        unsafe { tensa_direct_model_free(self.handle.as_ptr()) }
    }
}

impl DirectModel {
    /// Load a cached compiled bundle if `cache_root` is `Some` and present, otherwise build,
    /// compile, and load. When `cache_root` is `None`, compiles without persisting to disk and
    /// immediately removes the temporary ANE bundle directory after `loadWithQoS:`.
    /// # Errors
    /// Returns an error if MIL build, compilation, or ANE loading fails.
    pub fn open<F>(
        cache_root: Option<&Path>,
        key: &str,
        proc_count: usize,
        build: F,
    ) -> Result<Self, String>
    where
        F: FnOnce() -> Result<MilTextProgram, String>,
    {
        let mut load_ms = 0.0f64;
        let dir_c = if let Some(root) = cache_root {
            let dir = root.join(key);
            let dir_c =
                CString::new(dir.as_os_str().as_encoded_bytes()).map_err(|e| e.to_string())?;
            let mut err = [0u8; 512];
            // SAFETY: pointers remain valid for the duration of this synchronous call.
            let cached_raw = unsafe {
                tensa_direct_model_try_load_cached(dir_c.as_ptr(), &mut load_ms, err.as_mut_ptr())
            };
            if let Some(handle) = NonNull::new(cached_raw) {
                return Ok(Self {
                    handle,
                    stats: DirectModelStats {
                        cached: true,
                        compile_ms: 0.0,
                        load_ms,
                        proc_count,
                        raw_weight_bytes: 0,
                    },
                });
            }
            dir_c
        } else {
            CString::default()
        };

        let prog = build()?;
        if prog.proc_count != proc_count {
            return Err(format!(
                "direct model proc_count mismatch: built {} vs expected {proc_count}",
                prog.proc_count
            ));
        }
        let mut compile_ms = 0.0f64;
        let mut err2 = [0u8; 512];
        let w_ptr = if prog.weights_bin.is_empty() {
            std::ptr::null()
        } else {
            prog.weights_bin.as_ptr()
        };
        // SAFETY: MIL and weight buffers remain alive for the entire call.
        let raw = unsafe {
            tensa_direct_model_compile_and_load(
                dir_c.as_ptr(),
                prog.mil_text.as_ptr(),
                prog.mil_text.len(),
                w_ptr,
                prog.weights_bin.len(),
                &mut compile_ms,
                &mut load_ms,
                err2.as_mut_ptr(),
            )
        };
        let handle = NonNull::new(raw).ok_or_else(|| format!("{key}: {}", decode_err(&err2)))?;
        Ok(Self {
            handle,
            stats: DirectModelStats {
                cached: false,
                compile_ms,
                load_ms,
                proc_count,
                raw_weight_bytes: prog.weights_bin.len(),
            },
        })
    }

    /// Load a cached compiled bundle if present, otherwise build, compile, load, and cache.
    /// # Errors
    /// Returns an error if MIL build, compilation, or ANE loading fails.
    pub fn open_cached<F>(
        cache_root: &Path,
        key: &str,
        proc_count: usize,
        build: F,
    ) -> Result<Self, String>
    where
        F: FnOnce() -> Result<MilTextProgram, String>,
    {
        Self::open(Some(cache_root), key, proc_count, build)
    }

    /// Compile and load directly without persisting any compiled bundle on disk.
    /// # Errors
    /// Returns an error if MIL build, compilation, or ANE loading fails.
    pub fn open_uncached<F>(key: &str, proc_count: usize, build: F) -> Result<Self, String>
    where
        F: FnOnce() -> Result<MilTextProgram, String>,
    {
        Self::open(None, key, proc_count, build)
    }

    /// Return cache/compile/load statistics for this handle.
    #[must_use]
    pub fn stats(&self) -> DirectModelStats {
        self.stats
    }

    /// Map procedure `proc_idx` to pre-allocated input/output `IOSurface` objects.
    /// Multiple procedures in the same handle may share one `(in_surf, out_surf)` pair
    /// when executed sequentially on the owning worker thread.
    /// # Errors
    /// Returns an error if `proc_idx >= proc_count` or mapping fails.
    pub fn map_proc(
        &self,
        proc_idx: usize,
        in_surf: &DirectSurface,
        out_surf: &DirectSurface,
    ) -> Result<DirectRequest, String> {
        if proc_idx >= self.stats.proc_count {
            return Err(format!(
                "proc_idx {proc_idx} out of range (count {})",
                self.stats.proc_count
            ));
        }
        let p_u32 = u32::try_from(proc_idx).map_err(|_| "proc_idx overflow".to_string())?;
        let mut err = [0u8; 512];
        // SAFETY: ObjC wrapper retains `model`, `req`, and both `_ANEIOSurfaceObject`s.
        let raw = unsafe {
            tensa_direct_req_map(
                self.handle.as_ptr(),
                p_u32,
                in_surf.handle.as_ptr(),
                out_surf.handle.as_ptr(),
                err.as_mut_ptr(),
            )
        };
        let handle = NonNull::new(raw).ok_or_else(|| decode_err(&err))?;
        Ok(DirectRequest { handle })
    }
}

/// Pre-mapped `_ANERequest` bound to one `(DirectModel, proc_idx, in_surf, out_surf)`.
#[derive(Debug)]
pub struct DirectRequest {
    handle: NonNull<c_void>,
}

// SAFETY: Ownership may transfer to the handle's pinned worker thread; `&mut self` prevents races.
unsafe impl Send for DirectRequest {}

impl Drop for DirectRequest {
    fn drop(&mut self) {
        // SAFETY: unmaps IOSurfaces and releases retained ObjC objects exactly once.
        unsafe { tensa_direct_req_free(self.handle.as_ptr()) }
    }
}

impl DirectRequest {
    /// Evaluate via `_ANEClient -doEvaluateDirectWithModel:` (lowest latency on `S=64` `k1`).
    /// # Errors
    /// Returns an error if evaluation fails.
    pub fn eval_direct(&mut self, client: &mut DirectClient) -> Result<f64, String> {
        let mut elapsed_ms = 0.0f64;
        let mut err = [0u8; 512];
        // SAFETY: exclusive `&mut self` and `&mut client` prevent cross-thread handle contention.
        let ok = unsafe {
            tensa_direct_req_eval_direct(
                self.handle.as_ptr(),
                client.handle.as_ptr(),
                &mut elapsed_ms,
                err.as_mut_ptr(),
            )
        };
        if ok != 1 {
            return Err(decode_err(&err));
        }
        Ok(elapsed_ms)
    }

    /// Evaluate via `_ANEInMemoryModel -evaluateWithQoS:` (slight edge on `S=256`).
    /// # Errors
    /// Returns an error if evaluation fails.
    pub fn eval_qos(&mut self) -> Result<f64, String> {
        let mut elapsed_ms = 0.0f64;
        let mut err = [0u8; 512];
        // SAFETY: exclusive `&mut self` guarantees single-threaded execution on this handle.
        let ok = unsafe {
            tensa_direct_req_eval_qos(self.handle.as_ptr(), &mut elapsed_ms, err.as_mut_ptr())
        };
        if ok != 1 {
            return Err(decode_err(&err));
        }
        Ok(elapsed_ms)
    }
}

#[cfg(test)]
mod tests {
    use super::DirectSurface;

    #[test]
    fn direct_surface_zero_copy_lock_roundtrip() {
        let mut surf = DirectSurface::new_f16(128).expect("allocate IOSurface");
        let pattern: Vec<u16> = (0..128u16)
            .map(|i| i.wrapping_mul(37).wrapping_add(1))
            .collect();
        surf.with_write_f16(|dst| {
            assert_eq!(dst.len(), 128);
            dst.copy_from_slice(&pattern);
        })
        .expect("with_write_f16");
        let mut out = vec![0u16; 128];
        surf.with_read_f16(|src| {
            assert_eq!(src.len(), 128);
            out.copy_from_slice(src);
        })
        .expect("with_read_f16");
        assert_eq!(out, pattern);
    }

    #[test]
    fn direct_iosurface_metal_zero_copy_gpu_ane_gpu_coherency() {
        use half::f16;
        use tensa_core::{Backend as _, CommandList as _, DeviceBuffer as _, KernelEncoder as _};
        use tensa_metal::MetalContext;

        use super::{DirectClient, DirectModel, DirectZeroCopySurface};
        use crate::{MilBuilder, merge_mil_text_program};

        const C: usize = 64;
        const W: usize = 64;
        const N: usize = C * W;

        let ctx = MetalContext::new().expect("MetalContext");
        let in_zc = DirectZeroCopySurface::new_f16(&ctx, N).expect("in DirectZeroCopySurface");
        let out_zc = DirectZeroCopySurface::new_f16(&ctx, N).expect("out DirectZeroCopySurface");

        // 1. Prove exact pointer identity (zero-copy, identical virtual backing pages).
        assert_eq!(
            in_zc.base_address(),
            in_zc.metal_buffer().contents_ptr().expect("in ptr")
        );
        assert_eq!(
            out_zc.base_address(),
            out_zc.metal_buffer().contents_ptr().expect("out ptr")
        );
        assert_ne!(in_zc.base_address(), out_zc.base_address());

        // 2. Compile a minimal ANE conv1x1 (2.0 * Identity) DirectModel (uncached, zero disk
        //    leave).
        let mut w = vec![f16::from_f32(0.0); C * C];
        for i in 0..C {
            w[i * C + i] = f16::from_f32(2.0);
        }
        let model = DirectModel::open_uncached("zc_coherency_test", 1, || {
            let (mut b, x) = MilBuilder::new_text(C, W, "p00_");
            let kw = b.f16_const(&[C, C, 1, 1], &w)?;
            let y = b.conv1x1(&x, &kw, 1)?;
            let func = b.finish_text_func("p00", &y)?;
            merge_mil_text_program(&[func])
        })
        .expect("compile ANE identity*2");
        let mut req = model
            .map_proc(0, in_zc.surface(), out_zc.surface())
            .expect("map_proc");
        let mut client = DirectClient::new().expect("DirectClient");

        // 3. Compile two tiny Metal shaders: GPU writer -> in_zc, GPU reader <- out_zc.
        let lib = ctx
            .compile_source(
                "zc_test",
                r#"
                #include <metal_stdlib>
                using namespace metal;
                kernel void fill_in(device half *dst [[buffer(0)]],
                                    constant uint &seed [[buffer(1)]],
                                    uint gid [[thread_position_in_grid]]) {
                    float v = float((gid + seed * 13u) % 29u) * 0.25f - 3.0f;
                    dst[gid] = half(v);
                }
                kernel void copy_out(const device half *src [[buffer(0)]],
                                     device float *dst [[buffer(1)]],
                                     uint gid [[thread_position_in_grid]]) {
                    dst[gid] = float(src[gid]);
                }
                "#,
            )
            .expect("compile test Metal shaders");
        let fill_pipe = lib.pipeline("fill_in").expect("fill_in");
        let copy_pipe = lib.pipeline("copy_out").expect("copy_out");
        let verify_buf = ctx
            .alloc_buffer(N * 4, tensa_core::Placement::Host)
            .expect("verify_buf");

        // 4. Loop 5 iterations with CHANGING GPU inputs to verify SLC/L2 cache coherency across GPU
        //    write -> ANE compute -> GPU read with ZERO CPU memcpy!
        for iter in 0..5u32 {
            let mut b1 = ctx.begin_concurrent_batch(false).expect("batch 1");
            b1.set_kernel(&fill_pipe).expect("set_kernel");
            b1.set_buffer(0, in_zc.metal_view()).expect("set_buffer 0");
            b1.set_bytes(1, &iter.to_le_bytes()).expect("set_bytes");
            b1.dispatch_threads((N, 1, 1), (64, 1, 1))
                .expect("dispatch fill");
            b1.commit_and_wait().expect("commit fill");

            req.eval_direct(&mut client).expect("ANE eval_direct");

            let mut b2 = ctx.begin_concurrent_batch(false).expect("batch 2");
            b2.set_kernel(&copy_pipe).expect("set_kernel");
            b2.set_buffer(0, out_zc.metal_view()).expect("set_buffer 0");
            b2.set_buffer(1, verify_buf.view()).expect("set_buffer 1");
            b2.dispatch_threads((N, 1, 1), (64, 1, 1))
                .expect("dispatch copy");
            b2.commit_and_wait().expect("commit copy");

            let got = verify_buf.to_vec::<f32>().expect("read verify_buf");
            for (gid, &val) in got.iter().enumerate() {
                let expected = 2.0 * (((gid as u32 + iter * 13) % 29) as f32 * 0.25 - 3.0);
                assert!(
                    (val - expected).abs() < 1e-2,
                    "iter {iter} gid {gid}: got {val}, expected {expected} (stale cache or copy \
                     error)"
                );
            }
        }
    }

    #[test]
    fn direct_ane_scale_invariant_rmsnorm_accuracy() {
        use half::f16;

        use crate::{DirectClient, DirectModel, MilBuilder, merge_mil_text_program};

        const D: usize = 2048;
        const S: usize = 512;
        let eps: f32 = 1e-6;

        // Cover 6 orders of magnitude across real Qwen4 activations (L0 embed, L0 outlier, L39
        // outlier, near-zero, and extreme 2000.0 spikes) so neither FP16 overflow nor ANE FTZ
        // subnormal flushing can silently corrupt RMSNorm.
        let mut x_f32 = vec![0.0f32; D * S];
        for t in 0..S {
            let (base_amp, outlier_amp) = match t % 4 {
                0 => (0.0126f32, 0.0918f32),
                1 => (0.04f32, 2.47f32),
                2 => (2.0f32, 78.0f32),
                _ => (50.0f32, 2000.0f32),
            };
            for c in 0..D {
                let h = ((t as u32).wrapping_mul(2_654_435_761)
                    ^ (c as u32).wrapping_mul(2_246_822_519)) as f32
                    / (u32::MAX as f32)
                    * 2.0
                    - 1.0;
                x_f32[c * S + t] = if c == (t % D) {
                    outlier_amp
                } else {
                    h * base_amp * 1.732
                };
            }
        }
        let x_f16: Vec<u16> = x_f32.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
        let mut ref_f64 = vec![0.0f64; D * S];
        for t in 0..S {
            let mut sq = 0.0f64;
            for c in 0..D {
                let v = f16::from_bits(x_f16[c * S + t]).to_f64();
                sq += v * v;
            }
            let inv = 1.0 / (sq / (D as f64) + f64::from(eps)).sqrt();
            for c in 0..D {
                ref_f64[c * S + t] = f16::from_bits(x_f16[c * S + t]).to_f64() * inv;
            }
        }

        let model = DirectModel::open_uncached("tensa_rmsnorm_v3_sram_opt", 1, || {
            let (mut b, g) = MilBuilder::new_text(D, S, "p00_");
            let c_min = b.f16_scalar(1e-3);
            let c32 = b.f16_scalar(32.0);
            let c4 = b.f16_scalar(4.0);
            let c_seps = b.f16_scalar((16.0 * eps).sqrt());
            let mw = b.f16_const(&[1, D, 1, 1], &vec![f16::from_f32(1.0 / 128.0); D])?;
            let ag = b.abs(&g);
            let mr = b.reduce_max(&ag, &[1], true);
            let m = b.maximum(&mr, &c_min)?;
            let inv_m = b.inverse(&m, 0.0);
            let s_inv_m = b.mul(&inv_m, &c32)?;
            let u = b.mul(&g, &s_inv_m)?;
            let sq = b.mul(&u, &u)?;
            let mean = b.conv1x1(&sq, &mw, 1)?;
            let se = b.mul(&s_inv_m, &c_seps)?;
            let eu = b.mul(&se, &se)?;
            let me = b.add(&mean, &eu)?;
            let inv = b.rsqrt(&me, 0.0);
            let scale0 = b.mul(&s_inv_m, &inv)?;
            let scale = b.mul(&scale0, &c4)?;
            let y = b.mul(&g, &scale)?;
            let f = b.finish_text_func("p00", &y)?;
            merge_mil_text_program(&[f])
        })
        .expect("compile scale-invariant RMSNorm");

        let mut client = DirectClient::new().expect("DirectClient");
        let mut in_s = DirectSurface::new_f16(D * S).expect("in_s");
        let out_s = DirectSurface::new_f16(D * S).expect("out_s");
        in_s.write_f16(&x_f16).expect("write_f16");
        let mut req = model.map_proc(0, &in_s, &out_s).expect("map_proc");
        let _ = req.eval_direct(&mut client).expect("eval_direct");

        let mut got = vec![0u16; D * S];
        out_s.read_f16(&mut got).expect("read_f16");
        for bucket in 0..4 {
            let (mut e, mut d) = (0.0f64, 0.0f64);
            for t in (bucket..S).step_by(4) {
                for c in 0..D {
                    let r = ref_f64[c * S + t];
                    let g = f16::from_bits(got[c * S + t]).to_f64();
                    assert!(
                        g.is_finite(),
                        "non-finite RMSNorm output at bucket {bucket}"
                    );
                    e += r * r;
                    d += (r - g) * (r - g);
                }
            }
            let rel = (d / e.max(1e-30)).sqrt();
            assert!(
                rel < 0.002,
                "scale-invariant RMSNorm bucket {bucket} rel_l2={rel:.6} >= 0.002"
            );
        }
    }
}

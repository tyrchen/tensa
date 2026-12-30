//! Safe, single-thread VM wrapper over PocketPy v2.2.1 (`pocketpy.c` + `pkpy_helpers.c`,
//! `clade:DES-575`).
//!
//! All `unsafe` FFI interactions with PocketPy live strictly inside this crate so downstream
//! crates (including `tensa-script` and `tensa-lm-train`) keep `#![forbid(unsafe_code)]`.

mod ffi;
#[cfg(test)]
mod tests;
mod value;

use std::{
    cell::RefCell,
    ffi::{CStr, CString, c_char, c_int, c_void},
    fmt,
    marker::PhantomData,
    panic::{AssertUnwindSafe, catch_unwind},
    ptr,
    sync::{Mutex, Once},
};

use thiserror::Error;
pub use value::{PyArg, PyCallbackError, PyExcKind, PyReturn, PySlice, PyVal};
use value::{invoke_py_ref_with, ud_cell_dtor, write_return_value};

/// Maximum concurrent PocketPy VM slots supported by PocketPy v2.
pub const MAX_VM_SLOTS: usize = 16;

/// Upper bound on watchdog timeout (`1 hour`) to prevent signed `i64` overflow in PocketPy's
/// `clock() + timeout * (CLOCKS_PER_SEC / 1000)` arithmetic.
pub const MAX_WATCHDOG_TIMEOUT_MS: u64 = 3_600_000;

/// Maximum bytes retained in `VmHostState::captured_stdout` (`4 MiB`) to prevent host RAM DoS
/// from runaway `print(...)` loops.
const MAX_CAPTURED_STDOUT_BYTES: usize = 4 * 1024 * 1024;

static INIT_ONCE: Once = Once::new();
static VM_SLOTS: Mutex<[bool; MAX_VM_SLOTS]> = Mutex::new([false; MAX_VM_SLOTS]);

/// Errors returned by PocketPy VM setup, compilation, or execution.
#[derive(Debug, Error)]
pub enum PySysError {
    /// All 16 PocketPy VM slots are currently occupied.
    #[error("all {MAX_VM_SLOTS} PocketPy VM slots are currently in use")]
    NoFreeVmSlot,
    /// Input string contained an interior NUL byte.
    #[error("string contains interior NUL byte")]
    InteriorNul,
    /// Python raised an unhandled exception with a formatted traceback.
    #[error("{0}")]
    PythonException(String),
    /// Internal binding error.
    #[error("pocketpy internal error: {0}")]
    Internal(String),
}

/// Result alias for `tensa-pocketpy-sys`.
pub type Result<T> = std::result::Result<T, PySysError>;

/// Opaque registered Python type handle inside a [`PyVm`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PyTypeHandle(pub(crate) ffi::py_Type);

/// Opaque registered Python module handle inside a [`PyVm`].
#[derive(Debug, Clone, Copy)]
pub struct PyModuleHandle(ffi::py_GlobalRef);

/// Native callback function type registered in a [`PyVm`].
pub type NativeCallback =
    Box<dyn Fn(&[PyArg<'_>]) -> std::result::Result<PyReturn, PyCallbackError>>;

/// Print sink callback invoked whenever Python calls `print(...)`.
pub type PrintCallback = Box<dyn FnMut(&str)>;

/// Sandboxed source-loader callback invoked when Python executes `import <module>`.
///
/// Receives the relative module path requested by PocketPy (e.g. `"utils.py"` or
/// `"pkg/__init__.py"`) and returns `Some(utf8_source)` if authorized, or `None` to decline.
pub type ImportCallback = Box<dyn Fn(&str) -> Option<String>>;

struct VmHostState {
    types: ffi::PredefinedTypes,
    handlers: RefCell<Vec<NativeCallback>>,
    print_cb: RefCell<Option<PrintCallback>>,
    import_cb: RefCell<Option<ImportCallback>>,
    captured_stdout: RefCell<String>,
}

/// Configuration for creating a [`PyVm`].
#[derive(Debug, Clone)]
pub struct VmConfig {
    /// Maximum PocketPy VM heap bytes (`0` = unlimited). Defaults to 64 MiB.
    pub max_heap_bytes: usize,
    /// Optional execution timeout in milliseconds (`0` = unlimited). Defaults to 30 seconds.
    pub timeout_ms: u64,
}

impl Default for VmConfig {
    fn default() -> Self {
        Self {
            max_heap_bytes: 64 * 1024 * 1024,
            timeout_ms: 30_000,
        }
    }
}

/// Thread-safe handle allowing another thread to request cooperative `KeyboardInterrupt`
/// targeting strictly one specific [`PyVm`] slot without affecting sibling VMs.
#[derive(Debug, Clone, Copy)]
pub struct VmInterruptHandle {
    slot: usize,
}

impl VmInterruptHandle {
    /// Requests cooperative `KeyboardInterrupt` for this VM slot only.
    pub fn interrupt(&self) {
        // SAFETY: atomic store indexed by valid slot.
        unsafe {
            ffi::pkpy_request_vm_interrupt(self.slot as c_int);
        }
    }

    /// Clears this VM slot's per-VM interrupt flag.
    pub fn clear(&self) {
        // SAFETY: atomic store indexed by valid slot.
        unsafe {
            ffi::pkpy_clear_vm_interrupt(self.slot as c_int);
        }
    }
}

/// Single-threaded PocketPy v2.2.1 Virtual Machine instance.
///
/// `!Send` and `!Sync` by design: PocketPy VMs must only be accessed from their owning thread.
pub struct PyVm {
    slot: usize,
    types: ffi::PredefinedTypes,
    host_state: *mut VmHostState,
    max_heap_bytes: usize,
    timeout_ms: u64,
    _not_send_sync: PhantomData<*mut ()>,
}

impl fmt::Debug for PyVm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PyVm")
            .field("slot", &self.slot)
            .field("timeout_ms", &self.timeout_ms)
            .finish()
    }
}

impl PyVm {
    /// Creates a new isolated PocketPy VM on the current thread.
    ///
    /// # Errors
    /// Returns [`PySysError::NoFreeVmSlot`] if all 16 VM slots are currently occupied.
    pub fn new(config: VmConfig) -> Result<Self> {
        INIT_ONCE.call_once(|| {
            // SAFETY: called once before the first PocketPy allocation.
            unsafe {
                ffi::pkpy_install_tracked_allocator();
                ffi::py_initialize();
                ffi::pkpy_mark_initialized();
            }
        });

        let slot = {
            let mut guard = VM_SLOTS
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(idx) = guard.iter().position(|used| !*used) else {
                return Err(PySysError::NoFreeVmSlot);
            };
            guard[idx] = true;
            idx
        };

        // SAFETY: `slot` is exclusively owned by this `PyVm` on this thread. Reset with limit=0
        // during VM construction, lock down dangerous built-in modules (`stdc`, `pkpy`,
        // `time.sleep`, `input`), then arm the caller's per-VM heap limit.
        let types = unsafe {
            ffi::pkpy_clear_vm_interrupt(slot as c_int);
            ffi::pkpy_set_vm_heap_limit(slot as c_int, 0);
            ffi::py_switchvm(slot as c_int);
            ffi::py_resetvm();
            ffi::pkpy_lockdown_sandbox();
            ffi::pkpy_get_predefined_types()
        };

        let host_state = Box::into_raw(Box::new(VmHostState {
            types,
            handlers: RefCell::new(Vec::new()),
            print_cb: RefCell::new(None),
            import_cb: RefCell::new(None),
            captured_stdout: RefCell::new(String::new()),
        }));

        let clamped_timeout = config.timeout_ms.min(MAX_WATCHDOG_TIMEOUT_MS);

        // SAFETY: `host_state` outlives all VM operations until `Drop`.
        unsafe {
            ffi::py_setvmctx(host_state.cast::<c_void>());
            ffi::pkpy_set_print_callbacks(vm_print_trampoline, vm_flush_trampoline);
            ffi::pkpy_set_vm_heap_limit(slot as c_int, config.max_heap_bytes);
        }

        Ok(Self {
            slot,
            types,
            host_state,
            max_heap_bytes: config.max_heap_bytes,
            timeout_ms: clamped_timeout,
            _not_send_sync: PhantomData,
        })
    }

    #[inline]
    fn activate(&self) {
        // SAFETY: `self.slot` is owned by this `!Send` VM.
        unsafe {
            ffi::py_switchvm(self.slot as c_int);
        }
    }

    /// Sets a live print callback invoked whenever Python calls `print(...)`.
    pub fn set_print_callback(&self, cb: impl FnMut(&str) + 'static) {
        // SAFETY: `self.host_state` is valid for the lifetime of `self`.
        let state = unsafe { &*self.host_state };
        *state.print_cb.borrow_mut() = Some(Box::new(cb));
    }

    /// Installs a sandboxed `import` source-loader callback for this VM.
    ///
    /// By default (`pkpy_lockdown_sandbox`), filesystem imports are completely disabled. Only
    /// `.py` UTF-8 source files are ever forwarded to `cb`; `.pyc` bytecode paths are rejected.
    pub fn set_import_callback(&self, cb: impl Fn(&str) -> Option<String> + 'static) {
        self.activate();
        // SAFETY: `self.host_state` is valid for the lifetime of `self`.
        let state = unsafe { &*self.host_state };
        *state.import_cb.borrow_mut() = Some(Box::new(cb));
        // SAFETY: VM is active; `vm_import_trampoline` reads `host_state.import_cb`.
        unsafe {
            ffi::pkpy_set_import_callback(Some(vm_import_trampoline));
        }
    }

    /// Returns a `Send + Sync` handle that can cooperatively interrupt this specific VM slot
    /// without affecting other concurrent VMs in the same process.
    #[must_use]
    pub const fn interrupt_handle(&self) -> VmInterruptHandle {
        VmInterruptHandle { slot: self.slot }
    }

    /// Requests cooperative interruption (`KeyboardInterrupt`) across active PocketPy VMs.
    ///
    /// Safe to call from another thread or an async `SIGINT` (`Ctrl-C`) handler.
    pub fn request_interrupt() {
        // SAFETY: atomic store.
        unsafe {
            ffi::pkpy_request_interrupt();
        }
    }

    /// Clears any pending cooperative interrupt flag before starting a new script run.
    pub fn clear_interrupt() {
        // SAFETY: atomic store.
        unsafe {
            ffi::pkpy_clear_interrupt();
        }
    }

    /// Returns `true` if a cooperative interrupt has been requested.
    #[must_use]
    pub fn is_interrupted() -> bool {
        // SAFETY: atomic load.
        unsafe { ffi::pkpy_is_interrupted() }
    }

    /// Returns all stdout captured so far in this VM.
    #[must_use]
    pub fn captured_stdout(&self) -> String {
        // SAFETY: `self.host_state` is valid for the lifetime of `self`.
        let state = unsafe { &*self.host_state };
        state.captured_stdout.borrow().clone()
    }

    /// Clears the internal captured stdout buffer.
    pub fn clear_captured_stdout(&self) {
        // SAFETY: `self.host_state` is valid for the lifetime of `self`.
        let state = unsafe { &*self.host_state };
        state.captured_stdout.borrow_mut().clear();
    }

    /// Current total bytes allocated through PocketPy's tracked heap allocator across all VMs.
    #[must_use]
    pub fn heap_used_bytes() -> usize {
        // SAFETY: atomic load.
        unsafe { ffi::pkpy_heap_used_bytes() }
    }

    /// Current bytes allocated by this specific VM slot.
    #[must_use]
    pub fn vm_heap_used_bytes(&self) -> usize {
        // SAFETY: atomic load.
        unsafe { ffi::pkpy_vm_heap_used_bytes(self.slot as c_int) }
    }

    /// Triggers a PocketPy garbage collection cycle and returns the number of freed objects.
    #[must_use]
    pub fn gc_collect(&self) -> i32 {
        self.activate();
        // SAFETY: VM is active on this thread.
        unsafe { ffi::py_gc_collect() }
    }

    /// Creates and registers a new Python module (e.g., `"tensa"`).
    ///
    /// # Errors
    /// Returns [`PySysError::InteriorNul`] if `name` contains NUL.
    pub fn new_module(&self, name: &str) -> Result<PyModuleHandle> {
        self.activate();
        let c_name = CString::new(name).map_err(|_| PySysError::InteriorNul)?;
        // SAFETY: VM is active and `c_name` is NUL-terminated.
        let m = unsafe { ffi::py_newmodule(c_name.as_ptr()) };
        if m.is_null() {
            return Err(PySysError::Internal(format!(
                "failed to create module `{name}`"
            )));
        }
        Ok(PyModuleHandle(m))
    }

    /// Registers a custom Python type under `module` with automatic Rust `Drop` cleanup.
    ///
    /// # Errors
    /// Returns [`PySysError::InteriorNul`] if `name` contains NUL.
    pub fn new_type(&self, module: PyModuleHandle, name: &str) -> Result<PyTypeHandle> {
        self.activate();
        let c_name = CString::new(name).map_err(|_| PySysError::InteriorNul)?;
        // SAFETY: VM is active; `ud_cell_dtor` drops the `UdCell` payload when GC sweeps it.
        let tp = unsafe {
            ffi::py_newtype(
                c_name.as_ptr(),
                self.types.tp_object,
                module.0,
                Some(ud_cell_dtor),
            )
        };
        if tp == 0 {
            return Err(PySysError::Internal(format!(
                "failed to create type `{name}`"
            )));
        }
        // Mark custom Rust userdata types as `final` so Python subclasses cannot allocate
        // 0-byte userdata objects that trigger OOB drops in `ud_cell_dtor`.
        // SAFETY: `tp` is a valid non-zero type registered in this active VM.
        unsafe {
            ffi::py_tpsetfinal(tp);
        }
        Ok(PyTypeHandle(tp))
    }

    fn push_handler(&self, cb: NativeCallback) -> i64 {
        // SAFETY: `self.host_state` is valid for the lifetime of `self`.
        let state = unsafe { &*self.host_state };
        let mut handlers = state.handlers.borrow_mut();
        let id = handlers.len() as i64;
        handlers.push(cb);
        id
    }

    /// Binds a function with Python signature `sig` onto `module`.
    ///
    /// # Errors
    /// Returns [`PySysError::InteriorNul`] if `sig` contains NUL.
    pub fn bind_func(
        &self,
        module: PyModuleHandle,
        sig: &str,
        f: impl Fn(&[PyArg<'_>]) -> std::result::Result<PyReturn, PyCallbackError> + 'static,
    ) -> Result<()> {
        self.activate();
        let c_sig = CString::new(sig).map_err(|_| PySysError::InteriorNul)?;
        let id = self.push_handler(Box::new(f));
        // SAFETY: VM is active and `handler_trampoline` looks up `id` in `self.host_state`.
        unsafe {
            ffi::pkpy_bind_slotted_func(module.0, c_sig.as_ptr(), handler_trampoline, id);
        }
        Ok(())
    }

    /// Binds a method or magic method with Python signature `sig` onto custom type `ty`.
    ///
    /// # Errors
    /// Returns [`PySysError::InteriorNul`] if `sig` contains NUL.
    pub fn bind_method(
        &self,
        ty: PyTypeHandle,
        sig: &str,
        f: impl Fn(&[PyArg<'_>]) -> std::result::Result<PyReturn, PyCallbackError> + 'static,
    ) -> Result<()> {
        self.activate();
        let c_sig = CString::new(sig).map_err(|_| PySysError::InteriorNul)?;
        let id = self.push_handler(Box::new(f));
        // SAFETY: VM is active and `handler_trampoline` looks up `id` in `self.host_state`.
        unsafe {
            ffi::pkpy_bind_slotted_method(ty.0, c_sig.as_ptr(), handler_trampoline, id);
        }
        Ok(())
    }

    /// Binds a read-only property `name` onto custom type `ty`.
    ///
    /// # Errors
    /// Returns [`PySysError::InteriorNul`] if `name` contains NUL.
    pub fn bind_property(
        &self,
        ty: PyTypeHandle,
        name: &str,
        getter: impl Fn(&[PyArg<'_>]) -> std::result::Result<PyReturn, PyCallbackError> + 'static,
    ) -> Result<()> {
        self.activate();
        let c_name = CString::new(name).map_err(|_| PySysError::InteriorNul)?;
        let id = self.push_handler(Box::new(getter));
        // SAFETY: VM is active and `handler_trampoline` looks up `id` in `self.host_state`.
        unsafe {
            ffi::pkpy_bind_slotted_property(ty.0, c_name.as_ptr(), handler_trampoline, id, None, 0);
        }
        Ok(())
    }

    /// Sets Python `sys.argv` for this VM (`args[0]` becomes `sys.argv[0]`).
    ///
    /// # Errors
    /// Returns [`PySysError::InteriorNul`] if any argument contains an interior NUL byte.
    pub fn set_argv(&self, args: &[String]) -> Result<()> {
        self.activate();
        // PocketPy's `py_sys_setargv` starts at index 1 (skipping the host executable name).
        let mut c_args = Vec::with_capacity(args.len() + 1);
        c_args.push(CString::new("tensa").map_err(|_| PySysError::InteriorNul)?);
        for a in args {
            c_args.push(CString::new(a.as_str()).map_err(|_| PySysError::InteriorNul)?);
        }
        let mut ptrs: Vec<*mut c_char> = c_args.iter().map(|s| s.as_ptr().cast_mut()).collect();
        // SAFETY: VM is active and `ptrs` remains valid for the duration of `py_sys_setargv`.
        unsafe {
            ffi::py_sys_setargv(ptrs.len() as c_int, ptrs.as_mut_ptr());
        }
        Ok(())
    }

    /// Executes Python statements inside a specific registered module.
    ///
    /// # Errors
    /// Returns [`PySysError::PythonException`] on syntax or runtime errors.
    pub fn exec_in_module(
        &self,
        module: PyModuleHandle,
        source: &str,
        filename: &str,
    ) -> Result<()> {
        self.activate();
        let c_src = CString::new(source).map_err(|_| PySysError::InteriorNul)?;
        let c_file = CString::new(filename).map_err(|_| PySysError::InteriorNul)?;
        // SAFETY: VM is active; save stack watermark so exceptions unwind cleanly.
        let p0 = unsafe { ffi::pkpy_peek0() };
        // SAFETY: VM is active; `module.0` is a valid module handle created in this VM.
        let ok = unsafe {
            ffi::py_exec(
                c_src.as_ptr(),
                c_file.as_ptr(),
                ffi::PyCompileMode::Exec,
                module.0,
            )
        };
        if ok {
            Ok(())
        } else {
            Err(self.take_exception(p0))
        }
    }

    /// Evaluates a Python expression in `__main__` and converts the result into [`PyVal`].
    ///
    /// # Errors
    /// Returns [`PySysError::PythonException`] on syntax/runtime error or timeout.
    pub fn eval(&self, expr: &str) -> Result<PyVal> {
        self.activate();
        let c_expr = CString::new(expr).map_err(|_| PySysError::InteriorNul)?;
        // SAFETY: VM is active.
        let p0 = unsafe { ffi::pkpy_peek0() };
        let _ = unsafe { ffi::pkpy_vm_take_oom(self.slot as c_int) };
        if self.timeout_ms > 0 {
            // SAFETY: VM is active; `timeout_ms` is clamped <= `MAX_WATCHDOG_TIMEOUT_MS`.
            unsafe {
                ffi::py_watchdog_begin(self.timeout_ms as ffi::py_i64);
            }
        }
        // SAFETY: VM is active.
        let ok = unsafe { ffi::py_eval(c_expr.as_ptr(), ptr::null_mut()) };
        // SAFETY: always disarm watchdog (even when `timeout_ms == 0` because OOM/interrupt
        // may have armed `py_watchdog_begin(0)` mid-execution).
        unsafe {
            ffi::py_watchdog_end();
        }
        if !ok {
            return Err(self.take_exception(p0));
        }
        if unsafe { ffi::pkpy_vm_take_oom(self.slot as c_int) } {
            return Err(PySysError::PythonException(format!(
                "MemoryError: script exceeded heap budget of {} bytes",
                self.max_heap_bytes
            )));
        }
        // SAFETY: `py_retval()` holds the evaluation result.
        let ret = PyArg {
            raw: unsafe { ffi::py_retval() },
            types: self.types,
            _lifetime: PhantomData,
        };
        ret.to_val().map_err(|e| PySysError::Internal(e.message))
    }

    /// Calls a global Python function in `__main__` with `args` and returns its result as
    /// [`PyVal`].
    ///
    /// # Errors
    /// Returns [`PySysError::Internal`] if the global does not exist or
    /// [`PySysError::PythonException`] if the Python function raises an exception or exceeds
    /// `timeout_ms`.
    pub fn call_global(&self, func_name: &str, args: &[PyVal]) -> Result<PyVal> {
        self.activate();
        let c_name = CString::new(func_name).map_err(|_| PySysError::InteriorNul)?;
        // SAFETY: VM is active.
        let fn_ref = unsafe { ffi::pkpy_get_global_by_str(c_name.as_ptr()) };
        if fn_ref.is_null() {
            return Err(PySysError::Internal(format!(
                "Python global function `{func_name}` not found"
            )));
        }

        // SAFETY: VM is active; save stack watermark before pushing arguments.
        let p0 = unsafe { ffi::pkpy_peek0() };
        let _ = unsafe { ffi::pkpy_vm_take_oom(self.slot as c_int) };

        let mut arg_refs = Vec::with_capacity(args.len());
        for val in args {
            // SAFETY: VM is active.
            let slot = unsafe { ffi::py_pushtmp() };
            // SAFETY: VM is active.
            if let Err(err) = unsafe { write_return_value(slot, PyReturn::from_val(val.clone())) } {
                // SAFETY: clear any pending PocketPy exception and unwind stack to `p0`.
                unsafe { ffi::py_clearexc(p0) };
                return Err(PySysError::Internal(err.message));
            }
            arg_refs.push(slot);
        }

        let argv_ptr = arg_refs.first().copied().unwrap_or(ptr::null_mut());
        if self.timeout_ms > 0 {
            // SAFETY: VM is active.
            unsafe {
                ffi::py_watchdog_begin(self.timeout_ms as ffi::py_i64);
            }
        }
        // SAFETY: `arg_refs` live contiguously on PocketPy's value stack until popped below.
        let ok = unsafe { ffi::py_call(fn_ref, arg_refs.len() as c_int, argv_ptr) };
        // SAFETY: always disarm watchdog unconditionally.
        unsafe {
            ffi::py_watchdog_end();
        }

        if !ok {
            return Err(self.take_exception(p0));
        }

        for _ in 0..arg_refs.len() {
            // SAFETY: pop all pushed argument slots on the success path.
            unsafe { ffi::py_pop() };
        }

        if unsafe { ffi::pkpy_vm_take_oom(self.slot as c_int) } {
            return Err(PySysError::PythonException(format!(
                "MemoryError: script exceeded heap budget of {} bytes",
                self.max_heap_bytes
            )));
        }

        // SAFETY: `py_retval()` holds the return value.
        let ret = PyArg {
            raw: unsafe { ffi::py_retval() },
            types: self.types,
            _lifetime: PhantomData,
        };
        ret.to_val().map_err(|e| PySysError::Internal(e.message))
    }

    /// Executes a Python script in `__main__`.
    ///
    /// # Errors
    /// Returns [`PySysError::PythonException`] with a formatted traceback on syntax or runtime
    /// errors.
    pub fn exec(&self, source: &str, filename: &str) -> Result<()> {
        self.activate();
        let c_src = CString::new(source).map_err(|_| PySysError::InteriorNul)?;
        let c_file = CString::new(filename).map_err(|_| PySysError::InteriorNul)?;
        // SAFETY: VM is active.
        let p0 = unsafe { ffi::pkpy_peek0() };
        let _ = unsafe { ffi::pkpy_vm_take_oom(self.slot as c_int) };

        if self.timeout_ms > 0 {
            // SAFETY: VM is active and compiled with `PK_ENABLE_WATCHDOG=1`.
            unsafe {
                ffi::py_watchdog_begin(self.timeout_ms as ffi::py_i64);
            }
        }

        // SAFETY: VM is active; strings are NUL-terminated.
        let ok = unsafe {
            ffi::py_exec(
                c_src.as_ptr(),
                c_file.as_ptr(),
                ffi::PyCompileMode::Exec,
                ptr::null_mut(),
            )
        };

        // SAFETY: always disarm watchdog unconditionally.
        unsafe {
            ffi::py_watchdog_end();
        }

        if !ok {
            return Err(self.take_exception(p0));
        }
        if unsafe { ffi::pkpy_vm_take_oom(self.slot as c_int) } {
            return Err(PySysError::PythonException(format!(
                "MemoryError: script exceeded heap budget of {} bytes",
                self.max_heap_bytes
            )));
        }
        Ok(())
    }

    fn take_exception(&self, unwind_to: ffi::py_Ref) -> PySysError {
        // SAFETY: VM is active; `py_formatexc` returns heap memory freed with `py_free`.
        unsafe {
            let was_oom = ffi::pkpy_vm_take_oom(self.slot as c_int);
            let msg_ptr = ffi::py_formatexc();
            let text = if msg_ptr.is_null() {
                "unhandled Python exception".to_owned()
            } else {
                let s = CStr::from_ptr(msg_ptr).to_string_lossy().into_owned();
                ffi::py_free(msg_ptr.cast::<c_void>());
                s
            };
            ffi::py_clearexc(unwind_to);
            if ffi::pkpy_is_vm_interrupted(self.slot as c_int) {
                PySysError::PythonException("KeyboardInterrupt: interrupted by signal".to_owned())
            } else if was_oom {
                PySysError::PythonException(format!(
                    "MemoryError: script exceeded heap budget of {} bytes",
                    self.max_heap_bytes
                ))
            } else {
                PySysError::PythonException(enrich_dialect_hint(text))
            }
        }
    }
}

/// Re-entrantly invokes a function stored on module `module_name` (e.g. `"tensa"`) on the
/// currently active VM thread.
///
/// Intended for same-thread reverse-mode callbacks (such as activation checkpointing during
/// `loss.backward()`), requiring no non-`Send` module pointers in caller closures.
///
/// # Errors
/// Returns [`PyCallbackError`] if no VM is active on this thread, the module or attribute is
/// missing, or the Python callable raises an exception.
pub fn call_active_module_fn<R>(
    module_name: &str,
    func_name: &str,
    args: Vec<PyReturn>,
    extract: impl FnOnce(&PyArg<'_>) -> std::result::Result<R, PyCallbackError>,
) -> std::result::Result<R, PyCallbackError> {
    // SAFETY: inspects the thread-local active VM context.
    let ctx = unsafe { ffi::py_getvmctx() };
    if ctx.is_null() {
        return Err(PyCallbackError::runtime_error(
            "no active PocketPy VM on this thread",
        ));
    }
    // SAFETY: valid while the active `PyVm` is alive on this thread.
    let types = unsafe { (&*ctx.cast::<VmHostState>()).types };
    let c_mod = CString::new(module_name)
        .map_err(|_| PyCallbackError::value_error("module name contains interior NUL"))?;
    let c_name = CString::new(func_name)
        .map_err(|_| PyCallbackError::value_error("function name contains interior NUL"))?;
    // SAFETY: VM is active on this thread.
    let mod_ref = unsafe { ffi::py_getmodule(c_mod.as_ptr()) };
    if mod_ref.is_null() {
        return Err(PyCallbackError::runtime_error(format!(
            "module `{module_name}` not found on active VM"
        )));
    }
    // SAFETY: `mod_ref` is a registered module handle on the active VM.
    let fn_ref = unsafe { ffi::pkpy_get_dict_by_str(mod_ref, c_name.as_ptr()) };
    if fn_ref.is_null() {
        return Err(PyCallbackError::runtime_error(format!(
            "module function `{module_name}.{func_name}` not found"
        )));
    }
    // SAFETY: `fn_ref` is live in the active VM module dict.
    unsafe { invoke_py_ref_with(fn_ref, types, args, extract) }
}

fn enrich_dialect_hint(mut msg: String) -> String {
    if !msg.contains("SyntaxError") {
        return msg;
    }
    if msg.contains("finally") {
        msg.push_str(
            "\nHint: PocketPy v2 does not support `finally:`; use `try/except` or a `with` \
             context manager instead.",
        );
    } else if msg.contains("nonlocal") {
        msg.push_str(
            "\nHint: PocketPy v2 does not support `nonlocal`; capture mutable state in a 1-item \
             list or small class attribute.",
        );
    } else if msg.contains("@fstr-begin") {
        msg.push_str(
            "\nHint: PocketPy v2 does not concatenate adjacent f-strings; combine them into a \
             single f-string or join with `+`.",
        );
    } else if msg.contains("async ") || msg.contains("await ") {
        msg.push_str(
            "\nHint: PocketPy v2 is synchronous and does not support `async`/`await`; tensa \
             executes GPU work asynchronously underneath regular calls.",
        );
    }
    msg
}

impl Drop for PyVm {
    fn drop(&mut self) {
        // SAFETY: Disable heap cap before reset, reset the VM while `host_state` is still alive
        // so any `py_Dtor` runs cleanly, then detach and drop `host_state`, then release the slot.
        unsafe {
            ffi::pkpy_clear_vm_interrupt(self.slot as c_int);
            ffi::pkpy_set_vm_heap_limit(self.slot as c_int, 0);
            ffi::py_switchvm(self.slot as c_int);
            ffi::py_resetvm();
            ffi::py_setvmctx(ptr::null_mut());
            drop(Box::from_raw(self.host_state));
        }
        let mut guard = VM_SLOTS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard[self.slot] = false;
    }
}

unsafe extern "C" fn vm_print_trampoline(s: *const c_char) {
    if s.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `py_getvmctx()` points to `VmHostState` for the active VM.
        let ctx = unsafe { ffi::py_getvmctx() };
        if ctx.is_null() {
            return;
        }
        // SAFETY: valid for the lifetime of `PyVm`.
        let state = unsafe { &*ctx.cast::<VmHostState>() };
        // SAFETY: PocketPy passes a NUL-terminated UTF-8 string.
        let text = unsafe { CStr::from_ptr(s) }.to_string_lossy();
        {
            let mut buf = state.captured_stdout.borrow_mut();
            let remaining = MAX_CAPTURED_STDOUT_BYTES.saturating_sub(buf.len());
            if remaining > 0 {
                if text.len() <= remaining {
                    buf.push_str(&text);
                } else {
                    let mut cut = remaining;
                    while cut > 0 && !text.is_char_boundary(cut) {
                        cut -= 1;
                    }
                    buf.push_str(&text[..cut]);
                }
            }
        }
        if let Some(cb) = state.print_cb.borrow_mut().as_mut() {
            cb(&text);
        }
    }));
}

unsafe extern "C" fn vm_flush_trampoline() {}

unsafe extern "C" fn vm_import_trampoline(
    path: *const c_char,
    data_size: *mut c_int,
) -> *mut c_char {
    if path.is_null() {
        return ptr::null_mut();
    }
    let result = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `py_getvmctx()` points to `VmHostState` for the active VM.
        let ctx = unsafe { ffi::py_getvmctx() };
        if ctx.is_null() {
            return ptr::null_mut();
        }
        // SAFETY: valid for the lifetime of `PyVm`.
        let state = unsafe { &*ctx.cast::<VmHostState>() };
        // SAFETY: PocketPy passes a NUL-terminated path string.
        let Ok(rel_path) = unsafe { CStr::from_ptr(path) }.to_str() else {
            return ptr::null_mut();
        };
        // Reject compiled bytecode imports (`.pyc`); only source `.py` files are permitted.
        if !rel_path.ends_with(".py") {
            return ptr::null_mut();
        }
        let cb_guard = state.import_cb.borrow();
        let Some(cb) = cb_guard.as_ref() else {
            return ptr::null_mut();
        };
        let Some(source) = cb(rel_path) else {
            return ptr::null_mut();
        };
        let bytes = source.as_bytes();
        if bytes.contains(&0) {
            return ptr::null_mut();
        }
        let Ok(len_i32) = c_int::try_from(bytes.len()) else {
            return ptr::null_mut();
        };
        // SAFETY: PocketPy frees the returned buffer via `py_free()`.
        let buf = unsafe { ffi::pkpy_py_malloc(bytes.len() + 1) }.cast::<u8>();
        if buf.is_null() {
            return ptr::null_mut();
        }
        // SAFETY: `buf` has `bytes.len() + 1` writable bytes.
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), buf, bytes.len());
            *buf.add(bytes.len()) = 0;
            if !data_size.is_null() {
                *data_size = len_i32;
            }
        }
        buf.cast::<c_char>()
    }));
    result.unwrap_or(ptr::null_mut())
}

unsafe extern "C" fn handler_trampoline(argc: c_int, argv: *mut ffi::PyTValue) -> bool {
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: atomic flag check.
        if unsafe { ffi::pkpy_is_interrupted() } {
            return Err(PyCallbackError::keyboard_interrupt("interrupted by signal"));
        }
        // SAFETY: `py_getvmctx()` is installed on every `PyVm`.
        let ctx = unsafe { ffi::py_getvmctx() };
        if ctx.is_null() {
            return Err(PyCallbackError::runtime_error("missing VM host context"));
        }
        // SAFETY: valid for the active `PyVm`.
        let state = unsafe { &*ctx.cast::<VmHostState>() };

        let mut handler_id: ffi::py_i64 = -1;
        // SAFETY: `pkpy_current_handler_id` reads slot 0 of the active slotted `tp_function`.
        if !unsafe { ffi::pkpy_current_handler_id(&mut handler_id) } {
            return Err(PyCallbackError::runtime_error(
                "unable to resolve native handler id",
            ));
        }
        let idx = usize::try_from(handler_id)
            .map_err(|_| PyCallbackError::runtime_error("negative native handler id"))?;

        let n = usize::try_from(argc).unwrap_or(0);
        let mut args = Vec::with_capacity(n);
        for i in 0..n {
            // SAFETY: `argv` points to `argc` contiguous `PyTValue`s on PocketPy's value stack.
            let raw = unsafe { argv.add(i) };
            args.push(PyArg {
                raw,
                types: state.types,
                _lifetime: PhantomData,
            });
        }

        let handlers = state.handlers.borrow();
        let Some(func) = handlers.get(idx) else {
            return Err(PyCallbackError::runtime_error("invalid native handler id"));
        };
        let ret = func(&args)?;
        drop(handlers);

        // SAFETY: VM is active; writes directly into `py_retval()`.
        unsafe {
            write_return_value(ffi::py_retval(), ret)?;
        }
        Ok(())
    }));

    match outcome {
        Ok(Ok(())) => true,
        Ok(Err(err)) => {
            // SAFETY: VM is active.
            unsafe {
                raise_callback_error(&err);
            }
            false
        }
        Err(_) => {
            // SAFETY: VM is active.
            unsafe {
                raise_callback_error(&PyCallbackError::runtime_error(
                    "panic inside native Rust callback",
                ));
            }
            false
        }
    }
}

unsafe fn raise_callback_error(err: &PyCallbackError) {
    // SAFETY: VM is active.
    let ctx = unsafe { ffi::py_getvmctx() };
    let types = if ctx.is_null() {
        // SAFETY: pure C getter.
        unsafe { ffi::pkpy_get_predefined_types() }
    } else {
        // SAFETY: valid `VmHostState`.
        unsafe { (&*ctx.cast::<VmHostState>()).types }
    };
    let tp = match err.kind {
        PyExcKind::TypeError => types.tp_type_error,
        PyExcKind::ValueError => types.tp_value_error,
        PyExcKind::RuntimeError => types.tp_runtime_error,
        PyExcKind::IndexError => types.tp_index_error,
        PyExcKind::KeyError => types.tp_key_error,
        PyExcKind::ZeroDivisionError => types.tp_zero_division_error,
        PyExcKind::MemoryError => types.tp_memory_error,
        PyExcKind::PermissionError => types.tp_permission_error,
        PyExcKind::KeyboardInterrupt => types.tp_keyboard_interrupt,
    };
    let sanitized = err.message.replace('\0', " ");
    let c_msg = CString::new(sanitized).unwrap_or_else(|_| CString::default());
    // SAFETY: `pkpy_raise_str` passes `"%s"` so arbitrary characters cannot trigger format bugs.
    unsafe {
        ffi::pkpy_raise_str(tp, c_msg.as_ptr());
    }
}

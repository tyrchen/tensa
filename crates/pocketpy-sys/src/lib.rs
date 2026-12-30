//! Safe, single-thread VM wrapper over PocketPy v2.2.1 (`pocketpy.c` + `pkpy_helpers.c`,
//! `clade:DES-575`).
//!
//! All `unsafe` FFI interactions with PocketPy live strictly inside this crate so downstream
//! crates (including `tensa-script` and `tensa-lm-train`) keep `#![forbid(unsafe_code)]`.

mod ffi;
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
use value::{ud_cell_dtor, write_return_value};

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

struct VmHostState {
    types: ffi::PredefinedTypes,
    handlers: RefCell<Vec<NativeCallback>>,
    print_cb: RefCell<Option<PrintCallback>>,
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
        if self.timeout_ms > 0 {
            // SAFETY: balances `py_watchdog_begin`.
            unsafe {
                ffi::py_watchdog_end();
            }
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
        if self.timeout_ms > 0 {
            // SAFETY: balances `py_watchdog_begin`.
            unsafe {
                ffi::py_watchdog_end();
            }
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

        if self.timeout_ms > 0 {
            // SAFETY: balances `py_watchdog_begin`.
            unsafe {
                ffi::py_watchdog_end();
            }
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
            if was_oom {
                PySysError::PythonException(format!(
                    "MemoryError: script exceeded heap budget of {} bytes",
                    self.max_heap_bytes
                ))
            } else {
                PySysError::PythonException(text)
            }
        }
    }
}

impl Drop for PyVm {
    fn drop(&mut self) {
        // SAFETY: Disable heap cap before reset, reset the VM while `host_state` is still alive
        // so any `py_Dtor` runs cleanly, then detach and drop `host_state`, then release the slot.
        unsafe {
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

unsafe extern "C" fn handler_trampoline(argc: c_int, argv: *mut ffi::PyTValue) -> bool {
    let outcome = catch_unwind(AssertUnwindSafe(|| {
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
    };
    let sanitized = err.message.replace('\0', " ");
    let c_msg = CString::new(sanitized).unwrap_or_else(|_| CString::default());
    // SAFETY: `pkpy_raise_str` passes `"%s"` so arbitrary characters cannot trigger format bugs.
    unsafe {
        ffi::pkpy_raise_str(tp, c_msg.as_ptr());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basic_exec_and_print_capture() {
        let vm = PyVm::new(VmConfig::default()).expect("create vm");
        vm.exec("print('hello', 2 + 3)", "<test>").expect("exec");
        assert_eq!(vm.captured_stdout(), "hello 5\n");
    }

    #[test]
    fn custom_type_matmul_and_dtor() {
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };

        struct Dummy {
            val: f64,
            drops: Arc<AtomicUsize>,
        }
        impl Drop for Dummy {
            fn drop(&mut self) {
                self.drops.fetch_add(1, Ordering::SeqCst);
            }
        }

        let drops = Arc::new(AtomicUsize::new(0));
        {
            let vm = PyVm::new(VmConfig::default()).expect("create vm");
            let m = vm.new_module("demo").expect("module");
            let ty = vm.new_type(m, "Num").expect("type");
            let drops_c = Arc::clone(&drops);
            vm.bind_func(m, "num(v)", move |args| {
                let v = args[0].as_float()?;
                Ok(PyReturn::userdata(
                    ty,
                    Dummy {
                        val: v,
                        drops: Arc::clone(&drops_c),
                    },
                ))
            })
            .expect("bind num");
            let drops_m = Arc::clone(&drops);
            vm.bind_method(ty, "__matmul__(self, other)", move |args| {
                let a = args[0]
                    .downcast_ref::<Dummy>(ty)
                    .ok_or_else(|| PyCallbackError::type_error("expected Num"))?;
                let b = args[1]
                    .downcast_ref::<Dummy>(ty)
                    .ok_or_else(|| PyCallbackError::type_error("expected Num"))?;
                Ok(PyReturn::userdata(
                    ty,
                    Dummy {
                        val: a.val * b.val,
                        drops: Arc::clone(&drops_m),
                    },
                ))
            })
            .expect("bind matmul");
            vm.bind_property(ty, "val", move |args| {
                let a = args[0]
                    .downcast_ref::<Dummy>(ty)
                    .ok_or_else(|| PyCallbackError::type_error("expected Num"))?;
                Ok(PyReturn::Float(a.val))
            })
            .expect("bind val");

            vm.exec(
                "import demo\na = demo.num(6.0)\nb = demo.num(7.0)\nc = a @ b\nprint(c.val)\n",
                "<test>",
            )
            .expect("exec");
            assert_eq!(vm.captured_stdout().trim(), "42.0");
        }
        assert_eq!(drops.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn call_global_eval_dict_and_argv() {
        let vm = PyVm::new(VmConfig::default()).expect("create vm");
        vm.set_argv(&["train.py".to_owned(), "--lr".to_owned(), "0.01".to_owned()])
            .expect("set_argv");
        vm.exec(
            "import sys\ndef score(p, c, a):\n    return {'ok': a in c, 'len': len(p), 'argv0': \
             sys.argv[0]}\n",
            "<test>",
        )
        .expect("exec");
        let res = vm
            .call_global(
                "score",
                &[
                    PyVal::Str("hello".to_owned()),
                    PyVal::Str("answer is 42".to_owned()),
                    PyVal::Str("42".to_owned()),
                ],
            )
            .expect("call_global");
        assert_eq!(
            res,
            PyVal::Dict(vec![
                ("ok".to_owned(), PyVal::Bool(true)),
                ("len".to_owned(), PyVal::Int(5)),
                ("argv0".to_owned(), PyVal::Str("train.py".to_owned())),
            ])
        );
        let ev = vm.eval("1 + 2 * 3").expect("eval");
        assert_eq!(ev, PyVal::Int(7));
    }

    #[test]
    fn watchdog_aborts_infinite_loop() {
        let vm = PyVm::new(VmConfig {
            max_heap_bytes: 16 * 1024 * 1024,
            timeout_ms: 50,
        })
        .expect("create vm");
        let err = vm
            .exec("while True:\n    pass\n", "<loop>")
            .expect_err("expected timeout");
        let msg = err.to_string();
        assert!(
            msg.contains("TimeoutError"),
            "expected TimeoutError, got: {msg}"
        );
    }

    #[test]
    fn sandbox_blocks_stdc_pkpy_sleep_input_and_subclassing() {
        let vm = PyVm::new(VmConfig::default()).expect("create vm");
        let m = vm.new_module("demo2").expect("module");
        let _ty = vm.new_type(m, "Sealed").expect("type");

        assert!(vm.exec("import stdc\nstdc.malloc(16)\n", "<stdc>").is_err());
        assert!(
            vm.exec("import pkpy\npkpy.watchdog_end()\n", "<pkpy>")
                .is_err()
        );
        assert!(
            vm.exec("import time\ntime.sleep(0.01)\n", "<sleep>")
                .is_err()
        );
        assert!(vm.exec("input('x')\n", "<input>").is_err());
        assert!(
            vm.exec(
                "import demo2\nclass Evil(demo2.Sealed):\n    pass\n",
                "<subc>"
            )
            .is_err()
        );
        vm.exec("def f(a):\n    return a\n", "<f>").expect("def f");
        for _ in 0..50 {
            assert!(vm.call_global("f", &[]).is_err());
        }
        assert_eq!(
            vm.call_global("f", &[PyVal::Int(9)]).expect("ok"),
            PyVal::Int(9)
        );
    }

    #[test]
    fn per_vm_heap_limit_raises_memory_error_without_crashing() {
        let vm = PyVm::new(VmConfig {
            max_heap_bytes: 2 * 1024 * 1024,
            timeout_ms: 5_000,
        })
        .expect("create vm");
        let err = vm
            .exec(
                "xs = []\nfor i in range(100000):\n    xs.append('x' * 128)\n",
                "<oom>",
            )
            .expect_err("expected MemoryError");
        assert!(
            err.to_string().contains("MemoryError"),
            "expected MemoryError, got: {err}"
        );
    }
}

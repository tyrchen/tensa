//! Bidirectional Python value conversions, typed argument views, and RAII userdata cells
//! for `tensa-pocketpy-sys` (`clade:DES-575`).

use std::{
    any::{Any, TypeId},
    ffi::{CString, c_int, c_void},
    fmt,
    marker::PhantomData,
    panic::{AssertUnwindSafe, catch_unwind},
    ptr,
};

use crate::{PyTypeHandle, ffi};

/// Maximum container nesting depth when converting Python values to [`PyVal`].
const MAX_VAL_DEPTH: usize = 32;

/// Python exception category to raise from a native Rust callback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PyExcKind {
    /// Python `TypeError`.
    TypeError,
    /// Python `ValueError`.
    ValueError,
    /// Python `RuntimeError`.
    RuntimeError,
    /// Python `IndexError`.
    IndexError,
    /// Python `KeyError`.
    KeyError,
    /// Python `ZeroDivisionError`.
    ZeroDivisionError,
    /// Python `MemoryError`.
    MemoryError,
    /// Python `PermissionError`.
    PermissionError,
    /// Python `KeyboardInterrupt`.
    KeyboardInterrupt,
}

/// Error returned by a Rust native function to raise a Python exception.
#[derive(Debug, Clone)]
pub struct PyCallbackError {
    /// Exception class to raise.
    pub kind: PyExcKind,
    /// Human-readable message.
    pub message: String,
}

impl PyCallbackError {
    /// Creates a `TypeError`.
    #[must_use]
    pub fn type_error(msg: impl Into<String>) -> Self {
        Self {
            kind: PyExcKind::TypeError,
            message: msg.into(),
        }
    }

    /// Creates a `ValueError`.
    #[must_use]
    pub fn value_error(msg: impl Into<String>) -> Self {
        Self {
            kind: PyExcKind::ValueError,
            message: msg.into(),
        }
    }

    /// Creates a `RuntimeError`.
    #[must_use]
    pub fn runtime_error(msg: impl Into<String>) -> Self {
        Self {
            kind: PyExcKind::RuntimeError,
            message: msg.into(),
        }
    }

    /// Creates an `IndexError`.
    #[must_use]
    pub fn index_error(msg: impl Into<String>) -> Self {
        Self {
            kind: PyExcKind::IndexError,
            message: msg.into(),
        }
    }

    /// Creates a `MemoryError`.
    #[must_use]
    pub fn memory_error(msg: impl Into<String>) -> Self {
        Self {
            kind: PyExcKind::MemoryError,
            message: msg.into(),
        }
    }

    /// Creates a `PermissionError`.
    #[must_use]
    pub fn permission_error(msg: impl Into<String>) -> Self {
        Self {
            kind: PyExcKind::PermissionError,
            message: msg.into(),
        }
    }

    /// Creates a `KeyboardInterrupt`.
    #[must_use]
    pub fn keyboard_interrupt(msg: impl Into<String>) -> Self {
        Self {
            kind: PyExcKind::KeyboardInterrupt,
            message: msg.into(),
        }
    }
}

/// Owned bidirectional Python value for host <-> VM data exchange (`clade:DES-575`).
#[derive(Debug, Clone, PartialEq)]
pub enum PyVal {
    /// Python `None`.
    None,
    /// Python `bool`.
    Bool(bool),
    /// Python `int`.
    Int(i64),
    /// Python `float`.
    Float(f64),
    /// Python `str`.
    Str(String),
    /// Python `list` or `tuple`.
    List(Vec<PyVal>),
    /// Python `dict` with string keys.
    Dict(Vec<(String, PyVal)>),
}

impl PyVal {
    /// Extracts a finite floating-point number (`float` or `int`).
    #[must_use]
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Self::Float(v) => Some(v),
            Self::Int(i) => Some(i as f64),
            _ => None,
        }
    }
}

/// Return value produced by a safe Rust callback for PocketPy.
pub enum PyReturn {
    /// Python `None`.
    None,
    /// Python `NotImplemented` (useful in binary magic methods).
    NotImplemented,
    /// Python `bool`.
    Bool(bool),
    /// Python `int`.
    Int(i64),
    /// Python `float`.
    Float(f64),
    /// Python `str`.
    Str(String),
    /// Python `list` of nested return values.
    List(Vec<PyReturn>),
    /// Python `tuple` of nested return values.
    Tuple(Vec<PyReturn>),
    /// Python `dict` with string keys.
    Dict(Vec<(String, PyReturn)>),
    /// New custom Python userdata object of `ty`.
    Userdata {
        /// Registered Python type handle.
        ty: PyTypeHandle,
        /// Boxed payload stored in the userdata slot and dropped by `py_Dtor`.
        payload: Box<dyn Any>,
    },
}

impl fmt::Debug for PyReturn {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::None => f.write_str("PyReturn::None"),
            Self::NotImplemented => f.write_str("PyReturn::NotImplemented"),
            Self::Bool(b) => f.debug_tuple("PyReturn::Bool").field(b).finish(),
            Self::Int(i) => f.debug_tuple("PyReturn::Int").field(i).finish(),
            Self::Float(v) => f.debug_tuple("PyReturn::Float").field(v).finish(),
            Self::Str(s) => f.debug_tuple("PyReturn::Str").field(s).finish(),
            Self::List(v) => f.debug_tuple("PyReturn::List").field(v).finish(),
            Self::Tuple(v) => f.debug_tuple("PyReturn::Tuple").field(v).finish(),
            Self::Dict(v) => f.debug_tuple("PyReturn::Dict").field(v).finish(),
            Self::Userdata { ty, .. } => f
                .debug_struct("PyReturn::Userdata")
                .field("ty", ty)
                .finish_non_exhaustive(),
        }
    }
}

impl PyReturn {
    /// Constructs a custom userdata return value.
    #[must_use]
    pub fn userdata<T: 'static>(ty: PyTypeHandle, value: T) -> Self {
        Self::Userdata {
            ty,
            payload: Box::new(value),
        }
    }

    /// Converts an owned [`PyVal`] into a [`PyReturn`].
    #[must_use]
    pub fn from_val(val: PyVal) -> Self {
        match val {
            PyVal::None => Self::None,
            PyVal::Bool(b) => Self::Bool(b),
            PyVal::Int(i) => Self::Int(i),
            PyVal::Float(v) => Self::Float(v),
            PyVal::Str(s) => Self::Str(s),
            PyVal::List(items) => Self::List(items.into_iter().map(Self::from_val).collect()),
            PyVal::Dict(entries) => Self::Dict(
                entries
                    .into_iter()
                    .map(|(k, v)| (k, Self::from_val(v)))
                    .collect(),
            ),
        }
    }
}

/// Decoded Python slice `(start, stop, step)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PySlice {
    /// Optional start index.
    pub start: Option<i64>,
    /// Optional stop index.
    pub stop: Option<i64>,
    /// Optional step.
    pub step: Option<i64>,
}

/// Borrowed view over a single PocketPy value argument.
#[derive(Clone, Copy)]
pub struct PyArg<'a> {
    pub(crate) raw: ffi::py_Ref,
    pub(crate) types: ffi::PredefinedTypes,
    pub(crate) _lifetime: PhantomData<&'a ()>,
}

impl fmt::Debug for PyArg<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PyArg")
            .field("type_id", &self.raw_type())
            .finish()
    }
}

impl<'a> PyArg<'a> {
    #[inline]
    fn raw_type(&self) -> ffi::py_Type {
        // SAFETY: `raw` is a valid PocketPy stack/container reference for lifetime `'a`.
        unsafe { ffi::py_typeof(self.raw) }
    }

    /// Returns true if the value is `None`.
    #[must_use]
    pub fn is_none(&self) -> bool {
        // SAFETY: `raw` is valid for `'a`.
        unsafe { ffi::py_istype(self.raw, self.types.tp_none) }
    }

    /// Returns true if the value is a `bool`.
    #[must_use]
    pub fn is_bool(&self) -> bool {
        // SAFETY: `raw` is valid for `'a`.
        unsafe { ffi::py_istype(self.raw, self.types.tp_bool) }
    }

    /// Returns true if the value is an `int`.
    #[must_use]
    pub fn is_int(&self) -> bool {
        // SAFETY: `raw` is valid for `'a`.
        unsafe { ffi::py_istype(self.raw, self.types.tp_int) }
    }

    /// Returns true if the value is a `float`.
    #[must_use]
    pub fn is_float(&self) -> bool {
        // SAFETY: `raw` is valid for `'a`.
        unsafe { ffi::py_istype(self.raw, self.types.tp_float) }
    }

    /// Returns true if the value is a `str`.
    #[must_use]
    pub fn is_str(&self) -> bool {
        // SAFETY: `raw` is valid for `'a`.
        unsafe { ffi::py_istype(self.raw, self.types.tp_str) }
    }

    /// Returns true if the value is a `list`.
    #[must_use]
    pub fn is_list(&self) -> bool {
        // SAFETY: `raw` is valid for `'a`.
        unsafe { ffi::py_istype(self.raw, self.types.tp_list) }
    }

    /// Returns true if the value is a `tuple`.
    #[must_use]
    pub fn is_tuple(&self) -> bool {
        // SAFETY: `raw` is valid for `'a`.
        unsafe { ffi::py_istype(self.raw, self.types.tp_tuple) }
    }

    /// Returns true if the value is a `dict`.
    #[must_use]
    pub fn is_dict(&self) -> bool {
        // SAFETY: `raw` is valid for `'a`.
        unsafe { ffi::py_istype(self.raw, self.types.tp_dict) }
    }

    /// Returns true if the value is a `slice`.
    #[must_use]
    pub fn is_slice(&self) -> bool {
        // SAFETY: `raw` is valid for `'a`.
        unsafe { ffi::py_istype(self.raw, self.types.tp_slice) }
    }

    /// Returns true if the value has the registered custom type `ty`.
    #[must_use]
    pub fn is_type(&self, ty: PyTypeHandle) -> bool {
        // SAFETY: `raw` is valid for `'a`.
        unsafe { ffi::py_istype(self.raw, ty.0) }
    }

    /// Extracts a `bool`.
    pub fn as_bool(&self) -> Result<bool, PyCallbackError> {
        if self.is_bool() {
            // SAFETY: type verified above.
            Ok(unsafe { ffi::py_tobool(self.raw) })
        } else {
            Err(PyCallbackError::type_error("expected bool"))
        }
    }

    /// Extracts an `i64` integer.
    pub fn as_int(&self) -> Result<i64, PyCallbackError> {
        if self.is_int() {
            // SAFETY: type verified above.
            Ok(unsafe { ffi::py_toint(self.raw) })
        } else {
            Err(PyCallbackError::type_error("expected int"))
        }
    }

    /// Extracts an `f64` from either Python `float` or `int`.
    pub fn as_float(&self) -> Result<f64, PyCallbackError> {
        if self.is_float() {
            // SAFETY: type verified above.
            Ok(unsafe { ffi::py_tofloat(self.raw) })
        } else if self.is_int() {
            // SAFETY: type verified above.
            Ok(unsafe { ffi::py_toint(self.raw) } as f64)
        } else {
            Err(PyCallbackError::type_error("expected float or int"))
        }
    }

    /// Extracts a UTF-8 `str`.
    pub fn as_str(&self) -> Result<&'a str, PyCallbackError> {
        if !self.is_str() {
            return Err(PyCallbackError::type_error("expected str"));
        }
        let mut len: c_int = 0;
        // SAFETY: type verified as `tp_str`; PocketPy stores valid UTF-8 for lifetime `'a`.
        let ptr = unsafe { ffi::py_tostrn(self.raw, &mut len) };
        if ptr.is_null() || len < 0 {
            return Err(PyCallbackError::runtime_error("invalid string buffer"));
        }
        // SAFETY: slice length is checked non-negative and backed by PocketPy's string object.
        let bytes = unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), len as usize) };
        std::str::from_utf8(bytes)
            .map_err(|_| PyCallbackError::value_error("string is not valid UTF-8"))
    }

    /// Extracts items from a Python `list` or `tuple`.
    pub fn as_seq(&self) -> Result<Vec<PyArg<'a>>, PyCallbackError> {
        if self.is_list() {
            // SAFETY: verified `tp_list`.
            let n = unsafe { ffi::py_list_len(self.raw) };
            let mut out = Vec::with_capacity(usize::try_from(n).unwrap_or(0));
            for i in 0..n {
                // SAFETY: `0 <= i < n`.
                let item = unsafe { ffi::py_list_getitem(self.raw, i) };
                out.push(PyArg {
                    raw: item,
                    types: self.types,
                    _lifetime: PhantomData,
                });
            }
            Ok(out)
        } else if self.is_tuple() {
            // SAFETY: verified `tp_tuple`.
            let n = unsafe { ffi::py_tuple_len(self.raw) };
            let mut out = Vec::with_capacity(usize::try_from(n).unwrap_or(0));
            for i in 0..n {
                // SAFETY: `0 <= i < n`.
                let item = unsafe { ffi::py_tuple_getitem(self.raw, i) };
                out.push(PyArg {
                    raw: item,
                    types: self.types,
                    _lifetime: PhantomData,
                });
            }
            Ok(out)
        } else {
            Err(PyCallbackError::type_error("expected list or tuple"))
        }
    }

    /// Extracts `(key, value)` pairs from a Python `dict` whose keys are strings.
    pub fn as_dict_entries(&self) -> Result<Vec<(String, PyArg<'a>)>, PyCallbackError> {
        if !self.is_dict() {
            return Err(PyCallbackError::type_error("expected dict"));
        }
        struct DictCollector<'a> {
            types: ffi::PredefinedTypes,
            entries: Vec<(String, PyArg<'a>)>,
            err: Option<PyCallbackError>,
        }
        unsafe extern "C" fn visit_entry(
            key: ffi::py_Ref,
            val: ffi::py_Ref,
            ctx: *mut c_void,
        ) -> bool {
            // SAFETY: `ctx` is a valid `&mut DictCollector` for the duration of `pkpy_dict_iter`.
            let col = unsafe { &mut *ctx.cast::<DictCollector<'_>>() };
            let k_arg = PyArg {
                raw: key,
                types: col.types,
                _lifetime: PhantomData,
            };
            match k_arg.as_str() {
                Ok(k) => {
                    col.entries.push((
                        k.to_owned(),
                        PyArg {
                            raw: val,
                            types: col.types,
                            _lifetime: PhantomData,
                        },
                    ));
                    true
                }
                Err(e) => {
                    col.err = Some(e);
                    false
                }
            }
        }
        let mut collector = DictCollector {
            types: self.types,
            entries: Vec::new(),
            err: None,
        };
        // SAFETY: `self.raw` is verified `tp_dict`; `collector` lives for the call.
        let ok = unsafe {
            ffi::pkpy_dict_iter(
                self.raw,
                visit_entry,
                (&mut collector as *mut DictCollector<'a>).cast::<c_void>(),
            )
        };
        if let Some(err) = collector.err {
            return Err(err);
        }
        if !ok {
            return Err(PyCallbackError::runtime_error("failed to iterate dict"));
        }
        Ok(collector.entries)
    }

    /// Recursively converts this Python value into an owned [`PyVal`] (depth-capped).
    pub fn to_val(self) -> Result<PyVal, PyCallbackError> {
        self.to_val_depth(0)
    }

    fn to_val_depth(self, depth: usize) -> Result<PyVal, PyCallbackError> {
        if depth > MAX_VAL_DEPTH {
            return Err(PyCallbackError::value_error(
                "Python value nesting depth exceeds safety limit",
            ));
        }
        if self.is_none() {
            Ok(PyVal::None)
        } else if self.is_bool() {
            Ok(PyVal::Bool(self.as_bool()?))
        } else if self.is_int() {
            Ok(PyVal::Int(self.as_int()?))
        } else if self.is_float() {
            Ok(PyVal::Float(self.as_float()?))
        } else if self.is_str() {
            Ok(PyVal::Str(self.as_str()?.to_owned()))
        } else if self.is_list() || self.is_tuple() {
            let seq = self.as_seq()?;
            let mut out = Vec::with_capacity(seq.len());
            for item in &seq {
                out.push(item.to_val_depth(depth + 1)?);
            }
            Ok(PyVal::List(out))
        } else if self.is_dict() {
            let entries = self.as_dict_entries()?;
            let mut out = Vec::with_capacity(entries.len());
            for (k, v) in entries {
                out.push((k, v.to_val_depth(depth + 1)?));
            }
            Ok(PyVal::Dict(out))
        } else {
            Err(PyCallbackError::type_error(
                "unsupported Python value type for conversion to PyVal",
            ))
        }
    }

    /// Decodes a Python `slice` object (`start:stop:step`).
    pub fn as_slice(&self) -> Result<PySlice, PyCallbackError> {
        if !self.is_slice() {
            return Err(PyCallbackError::type_error("expected slice"));
        }
        let read_opt_int = |slot: c_int| -> Result<Option<i64>, PyCallbackError> {
            // SAFETY: `tp_slice` always has 3 slots `(start, stop, step)`.
            let sref = unsafe { ffi::py_getslot(self.raw, slot) };
            let arg = PyArg {
                raw: sref,
                types: self.types,
                _lifetime: PhantomData,
            };
            if arg.is_none() {
                Ok(None)
            } else {
                Ok(Some(arg.as_int()?))
            }
        };
        Ok(PySlice {
            start: read_opt_int(0)?,
            stop: read_opt_int(1)?,
            step: read_opt_int(2)?,
        })
    }

    /// Safely downcasts a custom userdata object of type `ty` to `&T`.
    ///
    /// Returns `&T` (never `&mut T`) so aliased arguments like `x + x` or `x @ x` are always
    /// sound; use interior mutability (`RefCell`) inside `T` when mutation is needed.
    pub fn downcast_ref<T: 'static>(&self, ty: PyTypeHandle) -> Option<&'a T> {
        if !self.is_type(ty) {
            return None;
        }
        // SAFETY: `ty` was registered by `PyVm::new_type`, which always stores `UdCell`.
        let raw_ud = unsafe { ffi::py_touserdata(self.raw) };
        if raw_ud.is_null() {
            return None;
        }
        // SAFETY: `UdCell` is stored inline in PocketPy's userdata block and lives for `'a`.
        let cell = unsafe { &*raw_ud.cast::<UdCell>() };
        if cell.type_id != TypeId::of::<T>() {
            return None;
        }
        cell.boxed.as_deref()?.downcast_ref::<T>()
    }

    /// Re-entrantly invokes this Python callable inside an active native callback and runs
    /// `extract` on the returned [`PyArg`].
    ///
    /// Saves PocketPy's value stack watermark (`p0`), pushes `args`, invokes `py_call`, and
    /// unwinds cleanly on error so Rust callers (such as `StepRunner` or `checkpoint`) can
    /// propagate Python exceptions cleanly.
    pub fn call_with<R>(
        &self,
        args: Vec<PyReturn>,
        extract: impl FnOnce(&PyArg<'_>) -> Result<R, PyCallbackError>,
    ) -> Result<R, PyCallbackError> {
        // SAFETY: `self.raw` is a live Python object reference on the active VM thread.
        unsafe { invoke_py_ref_with(self.raw, self.types, args, extract) }
    }
}

pub(crate) unsafe fn invoke_py_ref_with<R>(
    fn_ref: ffi::py_Ref,
    types: ffi::PredefinedTypes,
    args: Vec<PyReturn>,
    extract: impl FnOnce(&PyArg<'_>) -> Result<R, PyCallbackError>,
) -> Result<R, PyCallbackError> {
    // SAFETY: VM is active on the current thread.
    let p0 = unsafe { ffi::pkpy_peek0() };
    let mut arg_refs = Vec::with_capacity(args.len());
    for val in args {
        // SAFETY: VM is active.
        let slot = unsafe { ffi::py_pushtmp() };
        // SAFETY: VM is active.
        if let Err(err) = unsafe { write_return_value(slot, val) } {
            // SAFETY: unwind any pushed temporaries.
            unsafe { ffi::py_clearexc(p0) };
            return Err(err);
        }
        arg_refs.push(slot);
    }
    let argv_ptr = arg_refs.first().copied().unwrap_or(ptr::null_mut());
    // SAFETY: `fn_ref` and `arg_refs` are valid on the active VM stack.
    let ok = unsafe { ffi::py_call(fn_ref, arg_refs.len() as c_int, argv_ptr) };
    if !ok {
        // Preserve the nested Python exception kind and format before clearing so outer Rust
        // frames unwind cleanly without flattening KeyboardInterrupt/MemoryError/ValueError.
        let (kind, msg) = unsafe {
            let kind = match ffi::pkpy_match_exc_kind() {
                1 => PyExcKind::TypeError,
                2 => PyExcKind::ValueError,
                3 => PyExcKind::IndexError,
                4 => PyExcKind::KeyError,
                5 => PyExcKind::ZeroDivisionError,
                6 => PyExcKind::MemoryError,
                7 => PyExcKind::PermissionError,
                8 => PyExcKind::KeyboardInterrupt,
                _ => PyExcKind::RuntimeError,
            };
            let ptr = ffi::py_formatexc();
            let text = if ptr.is_null() {
                "Python callback raised an exception".to_owned()
            } else {
                let s = std::ffi::CStr::from_ptr(ptr).to_string_lossy().into_owned();
                ffi::py_free(ptr.cast::<c_void>());
                s
            };
            ffi::py_clearexc(p0);
            (kind, text)
        };
        return Err(PyCallbackError { kind, message: msg });
    }
    for _ in 0..arg_refs.len() {
        // SAFETY: balance `py_pushtmp` calls.
        unsafe { ffi::py_pop() };
    }
    let ret_arg = PyArg {
        // SAFETY: `py_retval()` holds the return value of `py_call`.
        raw: unsafe { ffi::py_retval() },
        types,
        _lifetime: PhantomData,
    };
    extract(&ret_arg)
}

/// Inline userdata cell stored inside every PocketPy object registered through `PyVm`.
#[repr(C)]
pub(crate) struct UdCell {
    pub(crate) type_id: TypeId,
    pub(crate) boxed: Option<Box<dyn Any>>,
}

pub(crate) unsafe extern "C" fn ud_cell_dtor(raw: *mut c_void) {
    if raw.is_null() {
        return;
    }
    // SAFETY: `raw` points to an initialized `UdCell` written by `write_return_value`.
    let cell = unsafe { &mut *raw.cast::<UdCell>() };
    if let Some(payload) = cell.boxed.take() {
        let _ = catch_unwind(AssertUnwindSafe(move || {
            drop(payload);
        }));
    }
}

pub(crate) unsafe fn write_return_value(
    out: ffi::py_OutRef,
    val: PyReturn,
) -> Result<(), PyCallbackError> {
    // SAFETY: delegates to depth-bounded helper.
    unsafe { write_return_value_depth(out, val, 0) }
}

unsafe fn write_return_value_depth(
    out: ffi::py_OutRef,
    val: PyReturn,
    depth: usize,
) -> Result<(), PyCallbackError> {
    if depth > MAX_VAL_DEPTH {
        return Err(PyCallbackError::value_error(
            "returned Python value nesting depth exceeds safety limit",
        ));
    }
    match val {
        PyReturn::None => unsafe { ffi::py_newnone(out) },
        PyReturn::NotImplemented => unsafe { ffi::py_newnotimplemented(out) },
        PyReturn::Bool(b) => unsafe { ffi::py_newbool(out, b) },
        PyReturn::Int(i) => unsafe { ffi::py_newint(out, i) },
        PyReturn::Float(v) => unsafe { ffi::py_newfloat(out, v) },
        PyReturn::Str(s) => {
            let c_str = CString::new(s).map_err(|_| {
                PyCallbackError::value_error("returned string contains interior NUL")
            })?;
            unsafe { ffi::py_newstr(out, c_str.as_ptr()) };
        }
        PyReturn::List(items) => {
            let list_ref = unsafe { ffi::py_pushtmp() };
            unsafe { ffi::py_newlist(list_ref) };
            for item in items {
                let elem_ref = unsafe { ffi::py_pushtmp() };
                let res = unsafe { write_return_value_depth(elem_ref, item, depth + 1) };
                if let Err(e) = res {
                    unsafe {
                        ffi::py_pop();
                        ffi::py_pop();
                    }
                    return Err(e);
                }
                unsafe {
                    ffi::py_list_append(list_ref, elem_ref);
                    ffi::py_pop();
                }
            }
            unsafe {
                *out = *list_ref;
                ffi::py_pop();
            }
        }
        PyReturn::Tuple(items) => {
            let n = c_int::try_from(items.len())
                .map_err(|_| PyCallbackError::value_error("tuple too large"))?;
            let tup_ref = unsafe { ffi::py_pushtmp() };
            unsafe { ffi::py_newtuple(tup_ref, n) };
            for (i, item) in items.into_iter().enumerate() {
                let elem_ref = unsafe { ffi::py_pushtmp() };
                let res = unsafe { write_return_value_depth(elem_ref, item, depth + 1) };
                if let Err(e) = res {
                    unsafe {
                        ffi::py_pop();
                        ffi::py_pop();
                    }
                    return Err(e);
                }
                unsafe {
                    ffi::py_tuple_setitem(tup_ref, i as c_int, elem_ref);
                    ffi::py_pop();
                }
            }
            unsafe {
                *out = *tup_ref;
                ffi::py_pop();
            }
        }
        PyReturn::Dict(entries) => {
            let dict_ref = unsafe { ffi::py_pushtmp() };
            unsafe { ffi::py_newdict(dict_ref) };
            for (k, v) in entries {
                let c_k = CString::new(k).map_err(|_| {
                    unsafe { ffi::py_pop() };
                    PyCallbackError::value_error("dict key contains interior NUL")
                })?;
                let val_ref = unsafe { ffi::py_pushtmp() };
                let res = unsafe { write_return_value_depth(val_ref, v, depth + 1) };
                if let Err(e) = res {
                    unsafe {
                        ffi::py_pop();
                        ffi::py_pop();
                    }
                    return Err(e);
                }
                let ok = unsafe { ffi::py_dict_setitem_by_str(dict_ref, c_k.as_ptr(), val_ref) };
                unsafe { ffi::py_pop() };
                if !ok {
                    unsafe { ffi::py_pop() };
                    return Err(PyCallbackError::runtime_error("dict insertion failed"));
                }
            }
            unsafe {
                *out = *dict_ref;
                ffi::py_pop();
            }
        }
        PyReturn::Userdata { ty, payload } => {
            let ud_size = c_int::try_from(std::mem::size_of::<UdCell>())
                .map_err(|_| PyCallbackError::runtime_error("UdCell size overflow"))?;
            let raw = unsafe { ffi::py_newobject(out, ty.0, 0, ud_size) };
            if raw.is_null() {
                return Err(PyCallbackError::runtime_error(
                    "failed to allocate PocketPy userdata object",
                ));
            }
            let type_id = (*payload).type_id();
            unsafe {
                ptr::write(
                    raw.cast::<UdCell>(),
                    UdCell {
                        type_id,
                        boxed: Some(payload),
                    },
                );
            }
        }
    }
    Ok(())
}

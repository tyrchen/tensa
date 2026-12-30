//! Low-level `extern "C"` FFI declarations for PocketPy v2.2.1.

#![allow(non_camel_case_types, dead_code)]

use std::ffi::{c_char, c_double, c_int, c_void};

pub type py_Type = i16;
pub type py_i64 = i64;
pub type py_f64 = c_double;
pub type py_Name = *mut c_void;
pub type py_Dtor = Option<unsafe extern "C" fn(*mut c_void)>;
pub type py_CFunction = unsafe extern "C" fn(c_int, *mut PyTValue) -> bool;

/// ABI-exact representation of PocketPy's 24-byte `py_TValue`.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct PyTValue {
    pub r#type: py_Type,
    pub is_ptr: bool,
    pub extra: c_int,
    pub payload: [u64; 2],
}

const _: () = assert!(std::mem::size_of::<PyTValue>() == 24);

pub type py_Ref = *mut PyTValue;
pub type py_GlobalRef = *mut PyTValue;
pub type py_OutRef = *mut PyTValue;

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub enum PyCompileMode {
    Exec = 0,
    Eval = 1,
    Single = 2,
    Reload = 3,
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct PredefinedTypes {
    pub tp_object: py_Type,
    pub tp_type: py_Type,
    pub tp_int: py_Type,
    pub tp_float: py_Type,
    pub tp_bool: py_Type,
    pub tp_str: py_Type,
    pub tp_list: py_Type,
    pub tp_tuple: py_Type,
    pub tp_dict: py_Type,
    pub tp_slice: py_Type,
    pub tp_none: py_Type,
    pub tp_not_implemented: py_Type,
    pub tp_type_error: py_Type,
    pub tp_value_error: py_Type,
    pub tp_runtime_error: py_Type,
    pub tp_index_error: py_Type,
    pub tp_key_error: py_Type,
    pub tp_timeout_error: py_Type,
    pub tp_zero_division_error: py_Type,
    pub tp_memory_error: py_Type,
    pub tp_permission_error: py_Type,
    pub tp_keyboard_interrupt: py_Type,
}

unsafe extern "C" {
    pub fn py_initialize();
    pub fn py_currentvm() -> c_int;
    pub fn py_switchvm(index: c_int);
    pub fn py_resetvm();
    pub fn py_getvmctx() -> *mut c_void;
    pub fn py_setvmctx(ctx: *mut c_void);
    pub fn py_gc_collect() -> c_int;
    pub fn py_free(ptr: *mut c_void);
    pub fn py_sys_setargv(argc: c_int, argv: *mut *mut c_char);

    pub fn py_exec(
        source: *const c_char,
        filename: *const c_char,
        mode: PyCompileMode,
        module: py_Ref,
    ) -> bool;
    pub fn py_eval(source: *const c_char, module: py_Ref) -> bool;
    pub fn py_call(f: py_Ref, argc: c_int, argv: py_Ref) -> bool;

    pub fn py_newmodule(path: *const c_char) -> py_GlobalRef;
    pub fn py_getmodule(path: *const c_char) -> py_GlobalRef;
    pub fn py_newtype(
        name: *const c_char,
        base: py_Type,
        module: py_GlobalRef,
        dtor: py_Dtor,
    ) -> py_Type;
    pub fn py_tpsetfinal(tp: py_Type);
    pub fn py_newobject(out: py_OutRef, tp: py_Type, slots: c_int, udsize: c_int) -> *mut c_void;

    pub fn py_retval() -> py_GlobalRef;
    pub fn py_pushtmp() -> py_Ref;
    pub fn py_pop();

    pub fn py_newint(out: py_OutRef, val: py_i64);
    pub fn py_newfloat(out: py_OutRef, val: py_f64);
    pub fn py_newbool(out: py_OutRef, val: bool);
    pub fn py_newstr(out: py_OutRef, val: *const c_char);
    pub fn py_newnone(out: py_OutRef);
    pub fn py_newnotimplemented(out: py_OutRef);

    pub fn py_newlist(out: py_OutRef);
    pub fn py_list_append(self_ref: py_Ref, val: py_Ref);
    pub fn py_list_len(self_ref: py_Ref) -> c_int;
    pub fn py_list_getitem(self_ref: py_Ref, i: c_int) -> py_Ref;

    pub fn py_newtuple(out: py_OutRef, n: c_int) -> py_Ref;
    pub fn py_tuple_len(self_ref: py_Ref) -> c_int;
    pub fn py_tuple_getitem(self_ref: py_Ref, i: c_int) -> py_Ref;
    pub fn py_tuple_setitem(self_ref: py_Ref, i: c_int, val: py_Ref);

    pub fn py_newdict(out: py_OutRef);
    pub fn py_dict_setitem_by_str(self_ref: py_Ref, key: *const c_char, val: py_Ref) -> bool;

    pub fn py_getslot(self_ref: py_Ref, i: c_int) -> py_Ref;

    pub fn py_istype(self_ref: py_Ref, tp: py_Type) -> bool;
    pub fn py_typeof(self_ref: py_Ref) -> py_Type;
    pub fn py_toint(self_ref: py_Ref) -> py_i64;
    pub fn py_tofloat(self_ref: py_Ref) -> py_f64;
    pub fn py_tobool(self_ref: py_Ref) -> bool;
    pub fn py_tostr(self_ref: py_Ref) -> *const c_char;
    pub fn py_tostrn(self_ref: py_Ref, size: *mut c_int) -> *const c_char;
    pub fn py_touserdata(self_ref: py_Ref) -> *mut c_void;

    pub fn py_checkexc() -> bool;
    pub fn py_clearexc(p0: py_Ref);
    pub fn py_formatexc() -> *mut c_char;

    pub fn py_watchdog_begin(timeout_ms: py_i64);
    pub fn py_watchdog_end();

    /* --- Helpers from vendor/pkpy_helpers.c --- */
    pub fn pkpy_get_predefined_types() -> PredefinedTypes;
    pub fn pkpy_raise_str(tp: py_Type, msg: *const c_char) -> bool;
    pub fn pkpy_bind_slotted_func(
        target: py_Ref,
        sig: *const c_char,
        f: py_CFunction,
        handler_id: py_i64,
    );
    pub fn pkpy_bind_slotted_method(
        tp: py_Type,
        sig: *const c_char,
        f: py_CFunction,
        handler_id: py_i64,
    );
    pub fn pkpy_bind_slotted_property(
        tp: py_Type,
        name: *const c_char,
        getter: py_CFunction,
        getter_id: py_i64,
        setter: Option<py_CFunction>,
        setter_id: py_i64,
    );
    pub fn pkpy_current_handler_id(out: *mut py_i64) -> bool;
    pub fn pkpy_set_print_callbacks(
        print_fn: unsafe extern "C" fn(*const c_char),
        flush_fn: unsafe extern "C" fn(),
    );
    pub fn pkpy_set_import_callback(
        import_fn: Option<unsafe extern "C" fn(*const c_char, *mut c_int) -> *mut c_char>,
    );
    pub fn pkpy_py_malloc(size: usize) -> *mut c_void;
    pub fn pkpy_get_global_by_str(name: *const c_char) -> py_Ref;
    pub fn pkpy_get_dict_by_str(target: py_Ref, name: *const c_char) -> py_Ref;
    pub fn pkpy_peek0() -> py_Ref;
    pub fn pkpy_match_exc_kind() -> c_int;
    pub fn pkpy_request_interrupt();
    pub fn pkpy_clear_interrupt();
    pub fn pkpy_is_interrupted() -> bool;
    pub fn pkpy_request_vm_interrupt(slot: c_int);
    pub fn pkpy_clear_vm_interrupt(slot: c_int);
    pub fn pkpy_is_vm_interrupted(slot: c_int) -> bool;
    pub fn pkpy_lockdown_sandbox();
    pub fn pkpy_dict_iter(
        dict_ref: py_Ref,
        cb: unsafe extern "C" fn(py_Ref, py_Ref, *mut c_void) -> bool,
        ctx: *mut c_void,
    ) -> bool;
    pub fn pkpy_install_tracked_allocator();
    pub fn pkpy_mark_initialized();
    pub fn pkpy_set_vm_heap_limit(slot: c_int, limit_bytes: usize);
    pub fn pkpy_vm_heap_used_bytes(slot: c_int) -> usize;
    pub fn pkpy_vm_take_oom(slot: c_int) -> bool;
    pub fn pkpy_heap_used_bytes() -> usize;
}

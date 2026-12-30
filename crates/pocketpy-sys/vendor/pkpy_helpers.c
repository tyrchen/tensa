/*
 * Thin C11 helper shim for tensa-pocketpy-sys (clade:DES-575).
 *
 * Isolates variadic exception formatting, ABI-exact predefined type IDs,
 * slotted Rust closure dispatch, dict iteration, strict sandbox lockdown
 * (stripping stdc/pkpy/time.sleep/input), and per-VM heap-budget tracking.
 */

#include "pocketpy.h"
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define PKPY_MAX_VMS 16

typedef struct pkpy_PredefinedTypes {
    py_Type tp_object;
    py_Type tp_type;
    py_Type tp_int;
    py_Type tp_float;
    py_Type tp_bool;
    py_Type tp_str;
    py_Type tp_list;
    py_Type tp_tuple;
    py_Type tp_dict;
    py_Type tp_slice;
    py_Type tp_none;
    py_Type tp_not_implemented;
    py_Type tp_type_error;
    py_Type tp_value_error;
    py_Type tp_runtime_error;
    py_Type tp_index_error;
    py_Type tp_key_error;
    py_Type tp_timeout_error;
    py_Type tp_zero_division_error;
} pkpy_PredefinedTypes;

pkpy_PredefinedTypes pkpy_get_predefined_types(void) {
    pkpy_PredefinedTypes t;
    t.tp_object = tp_object;
    t.tp_type = tp_type;
    t.tp_int = tp_int;
    t.tp_float = tp_float;
    t.tp_bool = tp_bool;
    t.tp_str = tp_str;
    t.tp_list = tp_list;
    t.tp_tuple = tp_tuple;
    t.tp_dict = tp_dict;
    t.tp_slice = tp_slice;
    t.tp_none = tp_NoneType;
    t.tp_not_implemented = tp_NotImplementedType;
    t.tp_type_error = tp_TypeError;
    t.tp_value_error = tp_ValueError;
    t.tp_runtime_error = tp_RuntimeError;
    t.tp_index_error = tp_IndexError;
    t.tp_key_error = tp_KeyError;
    t.tp_timeout_error = tp_TimeoutError;
    t.tp_zero_division_error = tp_ZeroDivisionError;
    return t;
}

bool pkpy_raise_str(py_Type tp, const char* msg) {
    return py_exception(tp, "%s", msg ? msg : "unknown error");
}

void pkpy_bind_slotted_func(py_Ref target, const char* sig, py_CFunction f, py_i64 handler_id) {
    py_Ref tmp = py_pushtmp();
    py_Name name = py_newfunction(tmp, sig, f, NULL, 1);
    py_newint(py_getslot(tmp, 0), handler_id);
    py_setdict(target, name, tmp);
    py_pop();
}

void pkpy_bind_slotted_method(py_Type tp, const char* sig, py_CFunction f, py_i64 handler_id) {
    py_Ref tmp = py_pushtmp();
    py_Name name = py_newfunction(tmp, sig, f, NULL, 1);
    py_newint(py_getslot(tmp, 0), handler_id);
    py_setdict(py_tpobject(tp), name, tmp);
    py_pop();
}

void pkpy_bind_slotted_property(
    py_Type tp,
    const char* name,
    py_CFunction getter,
    py_i64 getter_id,
    py_CFunction setter,
    py_i64 setter_id
) {
    py_Ref prop = py_pushtmp();
    py_newobject(prop, tp_property, 2, 0);

    py_Ref gtmp = py_pushtmp();
    py_newfunction(gtmp, "_get(self)", getter, NULL, 1);
    py_newint(py_getslot(gtmp, 0), getter_id);
    py_setslot(prop, 0, gtmp);
    py_pop();

    if (setter != NULL) {
        py_Ref stmp = py_pushtmp();
        py_newfunction(stmp, "_set(self, val)", setter, NULL, 1);
        py_newint(py_getslot(stmp, 0), setter_id);
        py_setslot(prop, 1, stmp);
        py_pop();
    } else {
        py_setslot(prop, 1, py_None());
    }

    py_setdict(py_tpobject(tp), py_name(name), prop);
    py_pop();
}

bool pkpy_current_handler_id(py_i64* out) {
    py_Ref f = py_inspect_currentfunction();
    if (!f) return false;
    *out = py_toint(py_getslot(f, 0));
    return true;
}

void pkpy_set_print_callbacks(void (*print_fn)(const char*), void (*flush_fn)(void)) {
    py_Callbacks* cb = py_callbacks();
    cb->print = print_fn;
    cb->flush = flush_fn;
}

py_Ref pkpy_get_global_by_str(const char* name) {
    return py_getglobal(py_name(name));
}

py_Ref pkpy_peek0(void) {
    return py_peek(0);
}

bool pkpy_dict_iter(
    py_Ref dict_ref,
    bool (*cb)(py_Ref key, py_Ref val, void* ctx),
    void* ctx
) {
    return py_dict_apply(dict_ref, cb, ctx);
}

/* --- Sandbox lockdown: strip stdc, pkpy, time.sleep, and builtins.input --- */

static bool pkpy_blocked_sleep(int argc, py_StackRef argv) {
    (void)argc;
    (void)argv;
    return py_exception(tp_PermissionError, "time.sleep() is disabled in the tensa sandbox");
}

static bool pkpy_blocked_input(int argc, py_StackRef argv) {
    (void)argc;
    (void)argv;
    return py_exception(tp_PermissionError, "input() is disabled in the tensa sandbox");
}

static int pkpy_blocked_getchr(void) {
    return -1; /* EOF */
}

static void pkpy_clear_type_if_valid(py_Type tp) {
    py_GlobalRef obj = py_tpobject(tp);
    if (obj) {
        py_cleardict(obj);
        py_tpsetfinal(tp);
    }
}

void pkpy_lockdown_sandbox(void) {
    /* 1. Strip raw-memory `stdc` module and every `tp_stdc_*` type (prevents __subclasses__ access). */
    py_GlobalRef stdc_mod = py_getmodule("stdc");
    if (stdc_mod) {
        py_cleardict(stdc_mod);
    }
    pkpy_clear_type_if_valid(tp_stdc_Memory);
    pkpy_clear_type_if_valid(tp_stdc_Char);
    pkpy_clear_type_if_valid(tp_stdc_UChar);
    pkpy_clear_type_if_valid(tp_stdc_Short);
    pkpy_clear_type_if_valid(tp_stdc_UShort);
    pkpy_clear_type_if_valid(tp_stdc_Int);
    pkpy_clear_type_if_valid(tp_stdc_UInt);
    pkpy_clear_type_if_valid(tp_stdc_Long);
    pkpy_clear_type_if_valid(tp_stdc_ULong);
    pkpy_clear_type_if_valid(tp_stdc_LongLong);
    pkpy_clear_type_if_valid(tp_stdc_ULongLong);
    pkpy_clear_type_if_valid(tp_stdc_Float);
    pkpy_clear_type_if_valid(tp_stdc_Double);
    pkpy_clear_type_if_valid(tp_stdc_Pointer);
    pkpy_clear_type_if_valid(tp_stdc_Bool);

    /* 2. Strip `pkpy` module (removes watchdog_end, ComputeThread, etc.). */
    py_GlobalRef pkpy_mod = py_getmodule("pkpy");
    if (pkpy_mod) {
        py_cleardict(pkpy_mod);
    }

    /* 3. Disable busy-wait `time.sleep`. */
    py_GlobalRef time_mod = py_getmodule("time");
    if (time_mod) {
        py_bindfunc(time_mod, "sleep", pkpy_blocked_sleep);
    }

    /* 4. Disable blocking `builtins.input` and stdin `getchr`. */
    py_GlobalRef builtins_mod = py_getmodule("builtins");
    if (builtins_mod) {
        py_bindfunc(builtins_mod, "input", pkpy_blocked_input);
    }
    py_Callbacks* cb = py_callbacks();
    cb->getchr = pkpy_blocked_getchr;
}

/* --- Per-VM atomic heap-budgeted allocator --- */

typedef struct pkpy_AllocHeader {
    size_t total_size;
    int32_t vm_idx;
    uint32_t _pad;
} pkpy_AllocHeader;

_Static_assert(sizeof(pkpy_AllocHeader) == 16, "pkpy_AllocHeader must be 16-byte aligned");

static _Atomic size_t g_pkpy_total_used = 0;
static _Atomic size_t g_vm_heap_used[PKPY_MAX_VMS];
static _Atomic size_t g_vm_heap_limit[PKPY_MAX_VMS];
static _Atomic int g_vm_oom[PKPY_MAX_VMS];
static _Atomic int g_pkpy_vm_ready = 0;

static int current_vm_slot(void) {
    if (!atomic_load_explicit(&g_pkpy_vm_ready, memory_order_acquire)) {
        return -1;
    }
    int idx = py_currentvm();
    if (idx >= 0 && idx < PKPY_MAX_VMS) {
        return idx;
    }
    return -1;
}

static void note_vm_alloc(int vm_idx, size_t delta) {
    atomic_fetch_add_explicit(&g_pkpy_total_used, delta, memory_order_relaxed);
    if (vm_idx >= 0 && vm_idx < PKPY_MAX_VMS) {
        size_t used = atomic_fetch_add_explicit(&g_vm_heap_used[vm_idx], delta, memory_order_relaxed) + delta;
        size_t limit = atomic_load_explicit(&g_vm_heap_limit[vm_idx], memory_order_relaxed);
        if (limit > 0 && used > limit) {
            int expected = 0;
            if (atomic_compare_exchange_strong_explicit(
                    &g_vm_oom[vm_idx], &expected, 1, memory_order_acq_rel, memory_order_relaxed)) {
                /* Trip the watchdog immediately so PocketPy unwinds cleanly at the next
                 * bytecode checkpoint instead of dereferencing a NULL malloc return. */
                py_watchdog_begin(0);
            }
        }
    }
}

static void note_vm_free(int vm_idx, size_t delta) {
    atomic_fetch_sub_explicit(&g_pkpy_total_used, delta, memory_order_relaxed);
    if (vm_idx >= 0 && vm_idx < PKPY_MAX_VMS) {
        atomic_fetch_sub_explicit(&g_vm_heap_used[vm_idx], delta, memory_order_relaxed);
    }
}

static void* pkpy_tracked_malloc(size_t size) {
    if (size > SIZE_MAX - sizeof(pkpy_AllocHeader)) return NULL;
    size_t total = size + sizeof(pkpy_AllocHeader);
    unsigned char* raw = (unsigned char*)malloc(total);
    if (!raw) return NULL;
    int vm_idx = current_vm_slot();
    pkpy_AllocHeader hdr = { total, (int32_t)vm_idx, 0 };
    memcpy(raw, &hdr, sizeof(hdr));
    note_vm_alloc(vm_idx, total);
    return raw + sizeof(pkpy_AllocHeader);
}

static void pkpy_tracked_free(void* ptr) {
    if (!ptr) return;
    unsigned char* raw = ((unsigned char*)ptr) - sizeof(pkpy_AllocHeader);
    pkpy_AllocHeader hdr;
    memcpy(&hdr, raw, sizeof(hdr));
    note_vm_free((int)hdr.vm_idx, hdr.total_size);
    free(raw);
}

static void* pkpy_tracked_realloc(void* ptr, size_t new_size) {
    if (!ptr) return pkpy_tracked_malloc(new_size);
    if (new_size == 0) {
        pkpy_tracked_free(ptr);
        return NULL;
    }
    if (new_size > SIZE_MAX - sizeof(pkpy_AllocHeader)) return NULL;
    unsigned char* raw = ((unsigned char*)ptr) - sizeof(pkpy_AllocHeader);
    pkpy_AllocHeader hdr;
    memcpy(&hdr, raw, sizeof(hdr));
    size_t new_total = new_size + sizeof(pkpy_AllocHeader);
    unsigned char* next = (unsigned char*)realloc(raw, new_total);
    if (!next) return NULL;
    if (new_total > hdr.total_size) {
        note_vm_alloc((int)hdr.vm_idx, new_total - hdr.total_size);
    } else if (hdr.total_size > new_total) {
        note_vm_free((int)hdr.vm_idx, hdr.total_size - new_total);
    }
    hdr.total_size = new_total;
    memcpy(next, &hdr, sizeof(hdr));
    return next + sizeof(pkpy_AllocHeader);
}

void pkpy_install_tracked_allocator(void) {
    for (int i = 0; i < PKPY_MAX_VMS; i++) {
        atomic_store_explicit(&g_vm_heap_used[i], 0, memory_order_relaxed);
        atomic_store_explicit(&g_vm_heap_limit[i], 0, memory_order_relaxed);
        atomic_store_explicit(&g_vm_oom[i], 0, memory_order_relaxed);
    }
    py_AppCallbacks* cb = py_appcallbacks();
    cb->malloc = pkpy_tracked_malloc;
    cb->realloc = pkpy_tracked_realloc;
    cb->free = pkpy_tracked_free;
}

void pkpy_mark_initialized(void) {
    atomic_store_explicit(&g_pkpy_vm_ready, 1, memory_order_release);
}

void pkpy_set_vm_heap_limit(int slot, size_t limit_bytes) {
    if (slot >= 0 && slot < PKPY_MAX_VMS) {
        atomic_store_explicit(&g_vm_oom[slot], 0, memory_order_release);
        atomic_store_explicit(&g_vm_heap_limit[slot], limit_bytes, memory_order_release);
    }
}

size_t pkpy_vm_heap_used_bytes(int slot) {
    if (slot >= 0 && slot < PKPY_MAX_VMS) {
        return atomic_load_explicit(&g_vm_heap_used[slot], memory_order_relaxed);
    }
    return 0;
}

bool pkpy_vm_take_oom(int slot) {
    if (slot >= 0 && slot < PKPY_MAX_VMS) {
        return atomic_exchange_explicit(&g_vm_oom[slot], 0, memory_order_acq_rel) != 0;
    }
    return false;
}

size_t pkpy_heap_used_bytes(void) {
    return atomic_load_explicit(&g_pkpy_total_used, memory_order_relaxed);
}

/*
 * Thin C11 helper shim for tensa-pocketpy-sys (clade:DES-575).
 *
 * Isolates variadic exception formatting, ABI-exact predefined type IDs,
 * slotted Rust closure dispatch, dict iteration, and atomic heap-budget tracking.
 */

#include "pocketpy.h"
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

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

bool pkpy_dict_iter(
    py_Ref dict_ref,
    bool (*cb)(py_Ref key, py_Ref val, void* ctx),
    void* ctx
) {
    return py_dict_apply(dict_ref, cb, ctx);
}

/* --- Atomic heap-budgeted allocator shared across PocketPy VMs --- */

#define PKPY_HDR_SIZE 16

static _Atomic size_t g_pkpy_heap_used = 0;
static _Atomic size_t g_pkpy_heap_limit = 0; /* 0 = unlimited */

static void* pkpy_tracked_malloc(size_t size) {
    size_t limit = atomic_load_explicit(&g_pkpy_heap_limit, memory_order_relaxed);
    if (size > SIZE_MAX - PKPY_HDR_SIZE) return NULL;
    size_t total = size + PKPY_HDR_SIZE;
    if (limit > 0) {
        size_t prev = atomic_fetch_add_explicit(&g_pkpy_heap_used, size, memory_order_relaxed);
        if (prev > limit || size > limit - prev) {
            atomic_fetch_sub_explicit(&g_pkpy_heap_used, size, memory_order_relaxed);
            return NULL;
        }
    } else {
        atomic_fetch_add_explicit(&g_pkpy_heap_used, size, memory_order_relaxed);
    }
    unsigned char* raw = (unsigned char*)malloc(total);
    if (!raw) {
        atomic_fetch_sub_explicit(&g_pkpy_heap_used, size, memory_order_relaxed);
        return NULL;
    }
    memcpy(raw, &size, sizeof(size_t));
    return raw + PKPY_HDR_SIZE;
}

static void pkpy_tracked_free(void* ptr) {
    if (!ptr) return;
    unsigned char* raw = ((unsigned char*)ptr) - PKPY_HDR_SIZE;
    size_t old_size = 0;
    memcpy(&old_size, raw, sizeof(size_t));
    atomic_fetch_sub_explicit(&g_pkpy_heap_used, old_size, memory_order_relaxed);
    free(raw);
}

static void* pkpy_tracked_realloc(void* ptr, size_t new_size) {
    if (!ptr) return pkpy_tracked_malloc(new_size);
    if (new_size == 0) {
        pkpy_tracked_free(ptr);
        return NULL;
    }
    if (new_size > SIZE_MAX - PKPY_HDR_SIZE) return NULL;
    unsigned char* raw = ((unsigned char*)ptr) - PKPY_HDR_SIZE;
    size_t old_size = 0;
    memcpy(&old_size, raw, sizeof(size_t));

    size_t limit = atomic_load_explicit(&g_pkpy_heap_limit, memory_order_relaxed);
    if (new_size > old_size) {
        size_t delta = new_size - old_size;
        size_t prev = atomic_fetch_add_explicit(&g_pkpy_heap_used, delta, memory_order_relaxed);
        if (limit > 0 && (prev > limit || delta > limit - prev)) {
            atomic_fetch_sub_explicit(&g_pkpy_heap_used, delta, memory_order_relaxed);
            return NULL;
        }
    }

    unsigned char* next = (unsigned char*)realloc(raw, new_size + PKPY_HDR_SIZE);
    if (!next) {
        if (new_size > old_size) {
            atomic_fetch_sub_explicit(&g_pkpy_heap_used, new_size - old_size, memory_order_relaxed);
        }
        return NULL;
    }
    if (new_size < old_size) {
        atomic_fetch_sub_explicit(&g_pkpy_heap_used, old_size - new_size, memory_order_relaxed);
    }
    memcpy(next, &new_size, sizeof(size_t));
    return next + PKPY_HDR_SIZE;
}

void pkpy_install_tracked_allocator(size_t limit_bytes) {
    atomic_store_explicit(&g_pkpy_heap_limit, limit_bytes, memory_order_relaxed);
    py_AppCallbacks* cb = py_appcallbacks();
    cb->malloc = pkpy_tracked_malloc;
    cb->realloc = pkpy_tracked_realloc;
    cb->free = pkpy_tracked_free;
}

void pkpy_set_heap_limit(size_t limit_bytes) {
    atomic_store_explicit(&g_pkpy_heap_limit, limit_bytes, memory_order_relaxed);
}

size_t pkpy_heap_used_bytes(void) {
    return atomic_load_explicit(&g_pkpy_heap_used, memory_order_relaxed);
}

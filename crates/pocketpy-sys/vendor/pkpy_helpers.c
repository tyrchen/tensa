/*
 * Thin C11 helper shim for tensa-pocketpy-sys (clade:DES-575).
 *
 * Isolates variadic exception formatting, ABI-exact predefined type IDs,
 * slotted Rust closure dispatch, dict iteration, strict sandbox lockdown
 * (stripping stdc/pkpy/time.sleep/input), and per-VM heap-budget tracking.
 */

#include "pocketpy.h"
#include <limits.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define PKPY_MAX_VMS 16

static py_Type pkpy_memory_error_type(void);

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
    py_Type tp_memory_error;
    py_Type tp_permission_error;
    py_Type tp_keyboard_interrupt;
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
    t.tp_memory_error = pkpy_memory_error_type();
    t.tp_permission_error = tp_PermissionError;
    t.tp_keyboard_interrupt = tp_KeyboardInterrupt;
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

void pkpy_set_import_callback(char* (*import_fn)(const char*, int*)) {
    py_Callbacks* cb = py_callbacks();
    cb->importfile = import_fn;
}

void* pkpy_py_malloc(size_t size) {
    return py_malloc(size);
}

py_Ref pkpy_get_global_by_str(const char* name) {
    return py_getglobal(py_name(name));
}

py_Ref pkpy_get_dict_by_str(py_Ref target, const char* name) {
    return py_getdict(target, py_name(name));
}

py_Ref pkpy_peek0(void) {
    return py_peek(0);
}

/* Maps the currently pending PocketPy exception to a numeric tag matching Rust `PyExcKind`.
 * 0 = RuntimeError (default), 1 = TypeError, 2 = ValueError, 3 = IndexError, 4 = KeyError,
 * 5 = ZeroDivisionError, 6 = MemoryError, 7 = PermissionError, 8 = KeyboardInterrupt. */
int pkpy_match_exc_kind(void) {
    if (py_matchexc(tp_KeyboardInterrupt)) return 8;
    py_Type mem_tp = pkpy_memory_error_type();
    if (mem_tp != tp_RuntimeError && py_matchexc(mem_tp)) return 6;
    if (py_matchexc(tp_PermissionError)) return 7;
    if (py_matchexc(tp_TypeError)) return 1;
    if (py_matchexc(tp_ValueError)) return 2;
    if (py_matchexc(tp_IndexError)) return 3;
    if (py_matchexc(tp_KeyError)) return 4;
    if (py_matchexc(tp_ZeroDivisionError)) return 5;
    return 0;
}

bool pkpy_dict_iter(
    py_Ref dict_ref,
    bool (*cb)(py_Ref key, py_Ref val, void* ctx),
    void* ctx
) {
    return py_dict_apply(dict_ref, cb, ctx);
}

/* --- Per-VM atomic heap-budgeted allocator & cooperative interrupt --- */

typedef struct pkpy_AllocHeader {
    size_t total_size;
    int32_t vm_idx;
    uint32_t _pad;
} pkpy_AllocHeader;

_Static_assert(sizeof(pkpy_AllocHeader) == 16, "pkpy_AllocHeader must be 16-byte aligned");

static _Atomic size_t g_pkpy_total_used = 0;
static _Atomic size_t g_vm_heap_used[PKPY_MAX_VMS];
static _Atomic size_t g_vm_heap_limit[PKPY_MAX_VMS];
static _Atomic size_t g_vm_oom_watermark[PKPY_MAX_VMS];
static _Atomic int g_vm_oom[PKPY_MAX_VMS];
static _Atomic int g_vm_interrupt[PKPY_MAX_VMS];
static py_Type g_vm_tp_memory_error[PKPY_MAX_VMS];
static _Atomic int g_pkpy_vm_ready = 0;
static _Atomic int g_pkpy_interrupt = 0;

static py_Type pkpy_memory_error_type(void) {
    int idx = py_currentvm();
    if (idx >= 0 && idx < PKPY_MAX_VMS && g_vm_tp_memory_error[idx] != 0) {
        return g_vm_tp_memory_error[idx];
    }
    return tp_RuntimeError;
}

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

void pkpy_request_interrupt(void) {
    atomic_store_explicit(&g_pkpy_interrupt, 1, memory_order_release);
}

void pkpy_clear_interrupt(void) {
    atomic_store_explicit(&g_pkpy_interrupt, 0, memory_order_release);
}

bool pkpy_is_interrupted(void) {
    if (atomic_load_explicit(&g_pkpy_interrupt, memory_order_acquire) != 0) {
        return true;
    }
    int slot = current_vm_slot();
    if (slot >= 0 && slot < PKPY_MAX_VMS) {
        return atomic_load_explicit(&g_vm_interrupt[slot], memory_order_acquire) != 0;
    }
    return false;
}

void pkpy_request_vm_interrupt(int slot) {
    if (slot >= 0 && slot < PKPY_MAX_VMS) {
        atomic_store_explicit(&g_vm_interrupt[slot], 1, memory_order_release);
    }
}

void pkpy_clear_vm_interrupt(int slot) {
    if (slot >= 0 && slot < PKPY_MAX_VMS) {
        atomic_store_explicit(&g_vm_interrupt[slot], 0, memory_order_release);
    }
}

bool pkpy_is_vm_interrupted(int slot) {
    if (atomic_load_explicit(&g_pkpy_interrupt, memory_order_acquire) != 0) {
        return true;
    }
    if (slot >= 0 && slot < PKPY_MAX_VMS) {
        return atomic_load_explicit(&g_vm_interrupt[slot], memory_order_acquire) != 0;
    }
    return false;
}

/* Overflow-safe pre-check of a single-shot allocation (`item_count * item_bytes * repeat`)
 * against both PocketPy's 32-bit `int` size limit AND the active VM's heap limit BEFORE C `malloc`. */
static bool pkpy_check_alloc_budget(size_t needed) {
    if (needed > (size_t)INT_MAX) {
        return py_exception(pkpy_memory_error_type(), "allocation exceeds safe 32-bit size limit");
    }
    int slot = current_vm_slot();
    if (slot < 0) {
        return true;
    }
    size_t limit = atomic_load_explicit(&g_vm_heap_limit[slot], memory_order_relaxed);
    if (limit == 0) {
        return true;
    }
    size_t used = atomic_load_explicit(&g_vm_heap_used[slot], memory_order_relaxed);
    if (used > limit || needed > limit - used) {
        return py_exception(pkpy_memory_error_type(), "allocation exceeds VM heap budget");
    }
    return true;
}

static bool pkpy_check_repeat_budget(size_t item_bytes, size_t item_count, py_i64 repeat) {
    if (repeat <= 0 || item_count == 0 || item_bytes == 0) {
        return true;
    }
    if (repeat > (py_i64)INT_MAX) {
        return py_exception(pkpy_memory_error_type(), "sequence repetition count exceeds limit");
    }
    size_t rep = (size_t)repeat;
    if (item_count > (size_t)INT_MAX / rep) {
        return py_exception(pkpy_memory_error_type(), "sequence repetition exceeds size limit");
    }
    size_t total_items = item_count * rep;
    if (total_items > SIZE_MAX / item_bytes) {
        return py_exception(pkpy_memory_error_type(), "sequence repetition exceeds VM heap budget");
    }
    return pkpy_check_alloc_budget(total_items * item_bytes);
}

static bool pkpy_guarded_seq_mul(int argc, py_StackRef argv, bool is_str) {
    if (argc != 2) {
        return py_exception(tp_TypeError, "expected 2 arguments");
    }
    /* Both __mul__(self, n) and __rmul__(self, n) receive (self=seq, n=int). */
    py_Ref seq = &argv[0];
    py_Ref cnt = &argv[1];
    if (py_istype(cnt, tp_int)) {
        py_i64 repeat = py_toint(cnt);
        if (is_str && py_istype(seq, tp_str)) {
            int len = 0;
            (void)py_tostrn(seq, &len);
            /* Short-circuit empty string or repeat <= 0 directly to avoid PocketPy's 32-bit
             * `for (int i = 0; i < n; i++)` signed-overflow UB on `"" * (1 << 32)`. */
            if (len == 0 || repeat <= 0) {
                py_newstr(py_retval(), "");
                return true;
            }
            if (!pkpy_check_repeat_budget(1, (size_t)len, repeat)) {
                return false;
            }
        } else if (!is_str && py_istype(seq, tp_list)) {
            int len = py_list_len(seq);
            if (len == 0 || repeat <= 0) {
                py_newlist(py_retval());
                return true;
            }
            if (!pkpy_check_repeat_budget(sizeof(py_TValue), (size_t)len, repeat)) {
                return false;
            }
        }
    }
    py_Ref cur = py_inspect_currentfunction();
    if (!cur) {
        return py_exception(tp_RuntimeError, "missing guarded wrapper function");
    }
    py_Ref orig = py_getslot(cur, 0);
    return py_call(orig, argc, argv);
}

static bool pkpy_guarded_str_mul(int argc, py_StackRef argv) {
    return pkpy_guarded_seq_mul(argc, argv, true);
}

static bool pkpy_guarded_str_rmul(int argc, py_StackRef argv) {
    return pkpy_guarded_seq_mul(argc, argv, true);
}

static bool pkpy_guarded_list_mul(int argc, py_StackRef argv) {
    return pkpy_guarded_seq_mul(argc, argv, false);
}

static bool pkpy_guarded_list_rmul(int argc, py_StackRef argv) {
    return pkpy_guarded_seq_mul(argc, argv, false);
}

static bool pkpy_guarded_str_pad(int argc, py_StackRef argv) {
    if (argc >= 2 && py_istype(&argv[1], tp_int)) {
        py_i64 width = py_toint(&argv[1]);
        if (width > 0) {
            if (width > (py_i64)INT_MAX || !pkpy_check_alloc_budget((size_t)width)) {
                return false;
            }
        }
    }
    py_Ref cur = py_inspect_currentfunction();
    if (!cur) {
        return py_exception(tp_RuntimeError, "missing guarded wrapper function");
    }
    return py_call(py_getslot(cur, 0), argc, argv);
}

static bool pkpy_guarded_str_replace(int argc, py_StackRef argv) {
    if (argc >= 3 && py_istype(&argv[0], tp_str) && py_istype(&argv[1], tp_str) && py_istype(&argv[2], tp_str)) {
        int s_len = 0, old_len = 0, new_len = 0;
        (void)py_tostrn(&argv[0], &s_len);
        (void)py_tostrn(&argv[1], &old_len);
        (void)py_tostrn(&argv[2], &new_len);
        if (new_len > old_len && s_len >= 0) {
            size_t max_matches = (old_len == 0) ? ((size_t)s_len + 1) : ((size_t)s_len / (size_t)old_len);
            if (argc >= 4 && py_istype(&argv[3], tp_int)) {
                py_i64 c = py_toint(&argv[3]);
                if (c >= 0 && (size_t)c < max_matches) {
                    max_matches = (size_t)c;
                }
            }
            size_t growth = (size_t)(new_len - old_len);
            if (max_matches > 0 && growth > (size_t)INT_MAX / max_matches) {
                return py_exception(pkpy_memory_error_type(), "str.replace result exceeds VM heap budget");
            }
            size_t est = (size_t)s_len + max_matches * growth;
            if (!pkpy_check_alloc_budget(est)) {
                return false;
            }
        }
    }
    py_Ref cur = py_inspect_currentfunction();
    if (!cur) {
        return py_exception(tp_RuntimeError, "missing guarded wrapper function");
    }
    return py_call(py_getslot(cur, 0), argc, argv);
}

static bool pkpy_guarded_str_join(int argc, py_StackRef argv) {
    if (argc == 2 && py_istype(&argv[0], tp_str) && (py_istype(&argv[1], tp_list) || py_istype(&argv[1], tp_tuple))) {
        int sep_len = 0;
        (void)py_tostrn(&argv[0], &sep_len);
        bool is_list = py_istype(&argv[1], tp_list);
        int n = is_list ? py_list_len(&argv[1]) : py_tuple_len(&argv[1]);
        size_t total = 0;
        if (n > 1 && sep_len > 0) {
            if (!pkpy_check_repeat_budget(1, (size_t)sep_len, (py_i64)(n - 1))) {
                return false;
            }
            total = (size_t)sep_len * (size_t)(n - 1);
        }
        /* Also accumulate every element's string length so `"".join(["x" * 100000] * 1000)`
         * (zero-length separator over aliased string references) cannot bypass the heap cap. */
        for (int i = 0; i < n; i++) {
            py_Ref elem = is_list ? py_list_getitem(&argv[1], i) : py_tuple_getitem(&argv[1], i);
            if (elem && py_istype(elem, tp_str)) {
                int elen = 0;
                (void)py_tostrn(elem, &elen);
                if (elen > 0) {
                    if ((size_t)elen > (size_t)INT_MAX - total) {
                        return py_exception(pkpy_memory_error_type(), "str.join result exceeds VM heap budget");
                    }
                    total += (size_t)elen;
                }
            }
        }
        if (total > 0 && !pkpy_check_alloc_budget(total)) {
            return false;
        }
    }
    py_Ref cur = py_inspect_currentfunction();
    if (!cur) {
        return py_exception(tp_RuntimeError, "missing guarded wrapper function");
    }
    return py_call(py_getslot(cur, 0), argc, argv);
}

static void pkpy_wrap_type_method(py_Type tp, const char* method_name, const char* sig, py_CFunction wrapper) {
    py_GlobalRef tp_obj = py_tpobject(tp);
    if (!tp_obj) return;
    py_Name name = py_name(method_name);
    py_Ref orig = py_getdict(tp_obj, name);
    if (!orig) return;
    py_TValue saved = *orig;
    py_Ref tmp = py_pushtmp();
    py_newfunction(tmp, sig, wrapper, NULL, 1);
    *py_getslot(tmp, 0) = saved;
    py_setdict(tp_obj, name, tmp);
    py_pop();
}

/* --- Sandbox lockdown: strip stdc, pkpy, time.sleep, input, importfile, and guard seq mul --- */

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

static char* pkpy_blocked_importfile(const char* path, int* data_size) {
    (void)path;
    (void)data_size;
    return NULL;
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

    /* 2. Strip `pkpy` and `array2d` modules (removes watchdog_end, ComputeThread, 38 GiB array2d bomb). */
    py_GlobalRef pkpy_mod = py_getmodule("pkpy");
    if (pkpy_mod) {
        py_cleardict(pkpy_mod);
    }
    py_GlobalRef array2d_mod = py_getmodule("array2d");
    if (array2d_mod) {
        py_cleardict(array2d_mod);
    }
    pkpy_clear_type_if_valid(tp_array2d_like);
    pkpy_clear_type_if_valid(tp_array2d_like_iterator);
    pkpy_clear_type_if_valid(tp_array2d);
    pkpy_clear_type_if_valid(tp_array2d_view);
    pkpy_clear_type_if_valid(tp_chunked_array2d);

    /* 3. Disable busy-wait `time.sleep`. */
    py_GlobalRef time_mod = py_getmodule("time");
    if (time_mod) {
        py_bindfunc(time_mod, "sleep", pkpy_blocked_sleep);
    }

    /* 4. Disable blocking `builtins.input`, stdin `getchr`, and default FS `importfile`.
     *    Also register `MemoryError` in `builtins` so heap/VRAM limits raise standard MemoryError. */
    py_GlobalRef builtins_mod = py_getmodule("builtins");
    if (builtins_mod) {
        py_bindfunc(builtins_mod, "input", pkpy_blocked_input);
        py_Type mem_tp = py_newtype("MemoryError", tp_Exception, builtins_mod, NULL);
        int cur_slot = py_currentvm();
        if (cur_slot >= 0 && cur_slot < PKPY_MAX_VMS) {
            g_vm_tp_memory_error[cur_slot] = mem_tp;
        }
    }
    py_Callbacks* cb = py_callbacks();
    cb->getchr = pkpy_blocked_getchr;
    cb->importfile = pkpy_blocked_importfile;

    /* 5. Guard single-shot `str`/`list` amplification against multi-GiB allocation bombs. */
    pkpy_wrap_type_method(tp_str, "__mul__", "__mul__(self, n)", pkpy_guarded_str_mul);
    pkpy_wrap_type_method(tp_str, "__rmul__", "__rmul__(self, n)", pkpy_guarded_str_rmul);
    pkpy_wrap_type_method(tp_list, "__mul__", "__mul__(self, n)", pkpy_guarded_list_mul);
    pkpy_wrap_type_method(tp_list, "__rmul__", "__rmul__(self, n)", pkpy_guarded_list_rmul);
    pkpy_wrap_type_method(tp_str, "zfill", "zfill(self, width)", pkpy_guarded_str_pad);
    pkpy_wrap_type_method(tp_str, "ljust", "ljust(self, width, fillchar=' ')", pkpy_guarded_str_pad);
    pkpy_wrap_type_method(tp_str, "rjust", "rjust(self, width, fillchar=' ')", pkpy_guarded_str_pad);
    pkpy_wrap_type_method(tp_str, "replace", "replace(self, old, new, count=-1)", pkpy_guarded_str_replace);
    pkpy_wrap_type_method(tp_str, "join", "join(self, iterable)", pkpy_guarded_str_join);
}

static void note_vm_alloc(int vm_idx, size_t delta) {
    atomic_fetch_add_explicit(&g_pkpy_total_used, delta, memory_order_relaxed);
    if (vm_idx >= 0 && pkpy_is_vm_interrupted(vm_idx)) {
        if (!py_checkexc()) {
            py_watchdog_begin(0);
        }
    }
    if (vm_idx >= 0 && vm_idx < PKPY_MAX_VMS) {
        size_t used = atomic_fetch_add_explicit(&g_vm_heap_used[vm_idx], delta, memory_order_relaxed) + delta;
        size_t limit = atomic_load_explicit(&g_vm_heap_limit[vm_idx], memory_order_relaxed);
        if (limit > 0 && used > limit) {
            /* Advance a 64 KiB high-water mark before re-arming the watchdog so allocations inside
             * PocketPy's own `TimeoutError` construction (`pk_vsprintf`) never re-arm the watchdog
             * before `OP_EXCEPTION_MATCH`, while any `try/except` loop that keeps allocating is
             * stopped again within 64 KiB. */
            atomic_store_explicit(&g_vm_oom[vm_idx], 1, memory_order_release);
            size_t wm = atomic_load_explicit(&g_vm_oom_watermark[vm_idx], memory_order_relaxed);
            if (used > wm && !py_checkexc()) {
                size_t next_wm = (used > SIZE_MAX - 65536) ? SIZE_MAX : (used + 65536);
                if (atomic_compare_exchange_strong_explicit(
                        &g_vm_oom_watermark[vm_idx], &wm, next_wm, memory_order_acq_rel, memory_order_relaxed)) {
                    py_watchdog_begin(0);
                }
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
        atomic_store_explicit(&g_vm_oom_watermark[i], 0, memory_order_relaxed);
        atomic_store_explicit(&g_vm_oom[i], 0, memory_order_relaxed);
        atomic_store_explicit(&g_vm_interrupt[i], 0, memory_order_relaxed);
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
        atomic_store_explicit(&g_vm_oom_watermark[slot], 0, memory_order_release);
        if (limit_bytes == 0) {
            atomic_store_explicit(&g_vm_heap_limit[slot], 0, memory_order_release);
        } else {
            /* Budget `limit_bytes` strictly on top of the VM's empty-runtime baseline so a
             * freshly initialized VM never starts already over budget. */
            size_t base = atomic_load_explicit(&g_vm_heap_used[slot], memory_order_acquire);
            size_t eff = (limit_bytes > SIZE_MAX - base) ? SIZE_MAX : (base + limit_bytes);
            atomic_store_explicit(&g_vm_heap_limit[slot], eff, memory_order_release);
        }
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

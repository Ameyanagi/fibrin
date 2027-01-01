#include "frame.h"

/* Each thread reserves disjoint blocks of tokens. Live tokens within a
 * frame stay ordered, including across recursive calls and rewinds. A
 * discarded token can never silently refer to the next value in its slot. */
_Thread_local FbFrame *fb_frame;
#define FB_BLOCK UINT64_C(4096)
static _Atomic FbRef next_block = 1;
static _Thread_local FbRef next_local, limit;

static FbRef reserve_block(void) {
    FbRef block = atomic_load_explicit(&next_block, memory_order_relaxed);
    do {
        if (block > UINT64_MAX - FB_BLOCK) {
            PyErr_SetString(PyExc_OverflowError, "exhausted Fibrin reference identifiers");
            return 0;
        }
    } while (!atomic_compare_exchange_weak_explicit(&next_block, &block, block + FB_BLOCK,
                                                    memory_order_relaxed, memory_order_relaxed));
    return block;
}

static FbRef fresh_token(void) {
    if (next_local == limit) {
        FbRef block = reserve_block();
        if (!block) return 0;
        next_local = block;
        limit = block + FB_BLOCK;
    }
    return next_local++;
}

/* Long-lived inputs are dense, even when converting one element creates
 * many short-lived handles. One block number covers 4096 owned references.
 * Grow the last block on demand, without copying earlier blocks. */
typedef struct {
    FbRef base;
    PyObject **items;
} FbPinBlock;

struct FbPins {
    size_t used, capacity;
    FbPinBlock *blocks;
};

FbRef fb_pin(FbRef ref) {
    PyObject *o = fb_lookup(ref);
    if (!o) return 0;
    FbFrame *f = fb_frame;
    if (!f->pins) {
        f->pins = PyMem_Calloc(1, sizeof(FbPins));
        if (!f->pins) goto oom;
    }
    FbPins *pins = f->pins;
    size_t index = pins->used / FB_BLOCK;
    size_t offset = pins->used % FB_BLOCK;
    if (!offset) {
        if (index == pins->capacity) {
            size_t cap = index ? index * 2 : 4;
            if (cap > PY_SSIZE_T_MAX / sizeof(FbPinBlock)) goto oom;
            FbPinBlock *blocks = PyMem_Realloc(pins->blocks, cap * sizeof(FbPinBlock));
            if (!blocks) goto oom;
            pins->blocks = blocks;
            pins->capacity = cap;
        }
        FbRef base = reserve_block();
        if (!base) return 0;
        pins->blocks[index] = (FbPinBlock){base, NULL};
    }
    FbPinBlock *block = &pins->blocks[index];
    if (!offset || (offset >= 16 && !(offset & (offset - 1)))) {
        size_t size = offset ? offset * 2 : 16;
        PyObject **items = PyMem_Realloc(block->items, size * sizeof(*items));
        if (!items) goto oom;
        block->items = items;
    }
    block->items[offset] = Py_NewRef(o);
    pins->used++;
    return block->base + offset;
oom:
    PyErr_NoMemory();
    return 0;
}

static PyObject *find_pin(const FbPins *pins, FbRef ref) {
    size_t lo = 0, hi = (pins->used + FB_BLOCK - 1) / FB_BLOCK;
    while (lo < hi) {
        size_t i = lo + (hi - lo) / 2;
        FbPinBlock block = pins->blocks[i];
        if (ref < block.base)
            hi = i;
        else if (ref - block.base >= FB_BLOCK)
            lo = i + 1;
        else {
            size_t offset = ref - block.base;
            return i * FB_BLOCK + offset < pins->used ? block.items[offset] : NULL;
        }
    }
    return NULL;
}

static void release_pins(FbPins *pins) {
    while (pins->used) {
        size_t i = --pins->used;
        PyObject **items = pins->blocks[i / FB_BLOCK].items;
        Py_DECREF(items[i % FB_BLOCK]);
        if (!(i % FB_BLOCK)) PyMem_Free(items);
    }
    PyMem_Free(pins->blocks);
    PyMem_Free(pins);
}

/* Greenlets can suspend the C stack that holds fb_frame. Blood also uses
 * thread-local trap targets, so overlapping stacks cannot enter the same
 * extension. Keep the identity in TLS, outside the possibly suspended stack.
 * Ordinary callbacks, even through another interpreter, are still nested. */
static _Thread_local FbStack active;

static PyObject *greenlet_current(FbState *state) {
    /* Never import an optional package or run a Python-level import hook. */
    if (!state || !state->greenlet_name) return NULL;
    PyObject *modules = PyImport_GetModuleDict();
    PyObject *module;
#if defined(Py_GIL_DISABLED) || defined(Py_TARGET_ABI3T)
    if (PyDict_GetItemRef(modules, state->greenlet_name, &module) <= 0) return NULL;
#else
    module = PyDict_GetItemWithError(modules, state->greenlet_name);
    if (!module) return NULL;
    Py_INCREF(module);
#endif
    PyObject *fn = NULL;
    if (PyModule_Check(module)) {
        PyObject *dict = PyModule_GetDict(module);
#if defined(Py_GIL_DISABLED) || defined(Py_TARGET_ABI3T)
        PyDict_GetItemStringRef(dict, "getcurrent", &fn);
#else
        fn = Py_XNewRef(PyDict_GetItemString(dict, "getcurrent"));
#endif
    }
    Py_DECREF(module);
    if (fn && !PyCFunction_Check(fn)) Py_CLEAR(fn);
    return fn;
}

static int check_stack(FbStack *next, FbState *state) {
    bool nested = active.thread == next->thread;
    next->getcurrent =
        nested && active.getcurrent ? Py_NewRef(active.getcurrent) : greenlet_current(state);
    if (!next->getcurrent) return PyErr_Occurred() ? -1 : 0;
    PyObject *current = PyObject_CallNoArgs(next->getcurrent);
    if (!current) return -1;
    /* An owning reference would stop an abandoned suspended greenlet from
     * unwinding its stack on collection. Only compare the identity. */
    next->stack = (uintptr_t)current;
    bool valid = !nested || active.stack == next->stack;
    if (nested && !active.getcurrent) {
        /* The callback imported greenlet after entering on the main stack. */
        PyObject *parent = PyObject_GetAttrString(current, "parent");
        valid = parent == Py_None;
        Py_XDECREF(parent);
    }
    Py_DECREF(current);
    if (valid) return 0;
    if (!PyErr_Occurred())
        PyErr_SetString(PyExc_RuntimeError,
                        "cannot enter Blood from another suspended Python stack");
    return -1;
}

int fb_begin(FbFrame *f, PyObject *module, FbState *state) {
    FbStack next = {.thread = PyThreadState_Get()};
    if (check_stack(&next, state) < 0) {
        Py_XDECREF(next.getcurrent);
        return -1;
    }
    memset(f, 0, offsetof(FbFrame, small));
    f->parent = fb_frame;
    f->module = module;
    f->state = state;
    f->capacity = 16;
    f->base = fresh_token();
    if (!f->base) {
        Py_XDECREF(next.getcurrent);
        return -1;
    }
    f->previous = active;
    active = next;
    f->objects = f->small;
    fb_frame = f;
    return 0;
}

static FbRef store_local(PyObject *o) {
    FbFrame *f = fb_frame;
    if (!f || f->capacity > PY_SSIZE_T_MAX / 2 / sizeof(FbLocal)) {
        PyErr_SetString(PyExc_RuntimeError, "Fibrin call frame exhausted");
        return 0;
    }
    if (f->used == f->capacity) {
        size_t capacity = f->capacity * 2;
        FbLocal *items = PyMem_Malloc(capacity * sizeof(*items));
        if (!items) {
            PyErr_NoMemory();
            return 0;
        }
        memcpy(items, f->objects, f->used * sizeof(*items));
        if (f->objects != f->small) PyMem_Free(f->objects);
        f->capacity = capacity;
        f->objects = items;
    }
    FbRef token = fresh_token();
    if (!token) return 0;
    f->objects[f->used++] = (FbLocal){token, o};
    return token;
}

FbRef fb_keep(PyObject *o) {
    if (!o) return 0;
    FbRef token = store_local(o);
    if (!token) Py_DECREF(o);
    return token;
}

/* A contiguous borrowed prefix avoids a tag or extra word per local.
 * Once conversion has produced owned temporaries, use ordinary slots. */
static FbRef borrow_input(PyObject *o) {
    FbFrame *f = fb_frame;
    if (f->used != f->nborrowed) return fb_keep(Py_NewRef(o));
    FbRef token = store_local(o);
    if (token) f->nborrowed++;
    return token;
}

/* The common case is a directly indexed token from the contiguous prefix
 * or the most recent run. Search only if nested calls left gaps. */
static inline size_t find_local(const FbFrame *f, FbRef ref) {
    size_t n = f->used;
    size_t i = (size_t)(ref - f->base - 1);
    if (i < n && f->objects[i].token == ref) return i;
    if (!n || ref <= f->base || ref > f->objects[n - 1].token) return SIZE_MAX;
    size_t back = (size_t)(f->objects[n - 1].token - ref);
    if (back < n && f->objects[n - 1 - back].token == ref) return n - 1 - back;
    size_t lo = 0, hi = n;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (f->objects[mid].token == ref) return mid;
        if (f->objects[mid].token < ref)
            lo = mid + 1;
        else
            hi = mid;
    }
    return SIZE_MAX;
}

PyObject *fb_lookup(FbRef ref) {
    FbFrame *f = fb_frame;
    if (f) {
        size_t i = find_local(f, ref);
        if (i != SIZE_MAX) return f->objects[i].value;
        if (f->pins) {
            PyObject *value = find_pin(f->pins, ref);
            if (value) return value;
        }
    }
    if (f && f->nroots) {
        PyObject *value = fb_lookup_root(f, ref);
        if (value || PyErr_Occurred()) return value;
    }
    PyErr_SetString(PyExc_ReferenceError,
                    "Python object belongs to a different Fibrin call or expired scope");
    return NULL;
}

FbRef fb_mark(void) {
    FbFrame *f = fb_frame;
    return f->used ? f->objects[f->used - 1].token : f->base;
}

int32_t fb_rewind(FbRef mark) {
    FbFrame *f = fb_frame;
    size_t count = 0;
    if (mark != f->base) {
        size_t i = find_local(f, mark);
        if (i == SIZE_MAX) {
            PyErr_SetString(PyExc_ReferenceError, "expired Fibrin checkpoint");
            return -1;
        }
        count = i + 1;
    }
    while (f->used > count && f->used > f->nborrowed)
        Py_DECREF(f->objects[--f->used].value);
    if (count < f->nborrowed) f->used = f->nborrowed = count;
    return 0;
}

/* A kernel frame owns only its argument handles and the loan capsules.
 * The base checkpoint cannot expire. Drop them before running constructors,
 * which can reenter this module or resize the exporters. */
void fb_return_loans(void) {
    fb_rewind(fb_frame->base);
}

void fb_converting_operand(bool active) {
    fb_frame->converting_operand = active;
}

/* Only emitted around service-free computations after conversion. */
void fb_detach(void) {
    if (!fb_frame->detached) fb_frame->detached = PyEval_SaveThread();
}

void fb_attach(void) {
    if (fb_frame->detached) {
        PyEval_RestoreThread(fb_frame->detached);
        fb_frame->detached = NULL;
    }
}

void fb_trap(void) {
    if (!fibrin_last_trap_code()) return;
    const char *msg = fibrin_last_trap_msg();
    PyObject *kind = PyExc_RuntimeError;
    if (msg && strstr(msg, "integer_overflow"))
        kind = PyExc_OverflowError;
    else if (msg && strstr(msg, "division_by_zero"))
        kind = PyExc_ZeroDivisionError;
    else if (msg && strstr(msg, "bounds_check"))
        kind = PyExc_IndexError;
    else if (msg && strstr(msg, "assertion_failed"))
        kind = PyExc_AssertionError;
    PyErr_SetString(kind, msg ? msg : "Blood runtime trap");
}

PyObject *fb_finish(FbFrame *f, FbRef result) {
    fb_attach();
    /* A C-side argument check can fail before this call ever enters
     * Blood. In that case the thread's last trap belongs to an older call. */
    if (!PyErr_Occurred()) fb_trap();
    PyObject *value = NULL;
    if (!PyErr_Occurred()) {
        if (result && f->used > f->nborrowed && f->objects[f->used - 1].token == result)
            value = f->objects[--f->used].value;
        else if (result)
            value = Py_XNewRef(fb_lookup(result));
        else
            PyErr_SetString(PyExc_RuntimeError, "Blood returned no result or exception");
    }

    PyObject *type, *error, *tb;
    if (!value) PyErr_Fetch(&type, &error, &tb);
    if (f->guard) atomic_store_explicit(&f->guard->borrows, 0, memory_order_release);
    if (f->snapshot) atomic_fetch_sub_explicit(&f->snapshot->borrows, 1, memory_order_release);
    fb_frame = f->parent;
    PyObject *getcurrent = active.getcurrent;
    active = f->previous;
    Py_XDECREF(getcurrent);
    Py_XDECREF(f->guard_object);
    Py_XDECREF(f->snapshot_object);
    Py_XDECREF(f->pending_links);
    for (size_t i = 0; i < f->nroots; i++)
        Py_DECREF(f->roots[i]);
    Py_XDECREF(f->borrowed_links);
    while (f->used > f->nborrowed)
        Py_DECREF(f->objects[--f->used].value);
    if (f->objects != f->small) PyMem_Free(f->objects);
    if (f->pins) release_pins(f->pins);
    if (!value) PyErr_Restore(type, error, tb);
    return value;
}

FbRef fb_capture(void) {
    PyObject *type, *value, *tb;
    PyErr_Fetch(&type, &value, &tb);
    if (!type) return 0;
    PyErr_NormalizeException(&type, &value, &tb);
    if (value && tb) PyException_SetTraceback(value, tb);
    Py_XDECREF(type);
    Py_XDECREF(tb);
    return fb_keep(value);
}

static PyObject *fb_error_class(const uint8_t *text, size_t len) {
    /* A nested exception is a single variant on a module exception class.
     * Do not resolve arbitrary paths through module objects or builtins. */
    const uint8_t *dot = len ? memchr(text, '.', len) : NULL;
    size_t size = dot ? (size_t)(dot - text) : len;
    PyObject *name = fb_attribute_name(text, size);
    if (!name) return NULL;
    PyObject *kind = PyObject_GetAttr(fb_frame->module, name);
    if (!dot && !kind && PyErr_ExceptionMatches(PyExc_AttributeError)) {
        PyErr_Clear();
        PyObject *builtins = PyImport_ImportModule("builtins");
        if (builtins) kind = PyObject_GetAttr(builtins, name);
        Py_XDECREF(builtins);
    }
    Py_DECREF(name);
    if (kind && !PyExceptionClass_Check(kind)) {
        Py_CLEAR(kind);
        PyErr_SetString(PyExc_TypeError, "expected an exception class");
    }
    if (kind && dot) {
        PyObject *parent = kind;
        PyObject *member = fb_attribute_name(dot + 1, len - size - 1);
        kind = member ? PyObject_GetAttr(parent, member) : NULL;
        Py_XDECREF(member);
        if (kind && (!PyExceptionClass_Check(kind) ||
                     !PyType_IsSubtype((PyTypeObject *)kind, (PyTypeObject *)parent))) {
            Py_CLEAR(kind);
            PyErr_SetString(PyExc_TypeError, "expected a nested exception class");
        }
        Py_DECREF(parent);
    }
    return kind;
}

static PyObject *fb_exception_instance(FbRef ref) {
    PyObject *value = fb_lookup(ref);
    if (value && !PyExceptionInstance_Check(value)) {
        PyErr_SetString(PyExc_TypeError, "expected an exception instance");
        return NULL;
    }
    return value;
}

FbRef fb_exception_type(FbRef ref, const uint8_t *kind, size_t n) {
    if (!ref) return fb_keep(fb_error_class(kind, n));
    PyObject *value = fb_exception_instance(ref);
    return value ? fb_keep(Py_NewRef((PyObject *)Py_TYPE(value))) : 0;
}

/* CPython adds implicit context when setting a new exception. Restoring
 * an exception captured from a callback must keep its context untouched. */
void fb_raise_instance(FbRef ref) {
    PyObject *value = fb_exception_instance(ref);
    if (value) PyErr_SetObject((PyObject *)Py_TYPE(value), value);
}

void fb_restore(FbRef ref, const uint8_t *kind, size_t n, const uint8_t *message, size_t len) {
    if (ref) {
        PyObject *value = fb_exception_instance(ref);
        if (!value) return;
        PyErr_Restore(Py_NewRef((PyObject *)Py_TYPE(value)), Py_NewRef(value),
                      PyException_GetTraceback(value));
        return;
    }
    if (PyErr_Occurred()) return;
    PyObject *cls = fb_error_class(kind, n);
    if (!cls) return;
    if (!len && cls == PyExc_StopIteration) {
        PyErr_SetNone(cls);
    } else {
        PyObject *msg = PyUnicode_FromStringAndSize((const char *)message, (Py_ssize_t)len);
        if (msg) PyErr_SetObject(cls, msg);
        Py_XDECREF(msg);
    }
    Py_DECREF(cls);
}

bool fb_provided(uint64_t i) {
    return i < fb_frame->nargs && fb_frame->args[i];
}
FbRef fb_arg(uint64_t i) {
    if (!fb_provided(i)) {
        PyErr_SetString(PyExc_SystemError, "missing bound argument");
        return 0;
    }
    return borrow_input(fb_frame->args[i]);
}
FbRef fb_receiver(void) {
    if (!fb_frame->receiver) {
        PyErr_SetString(PyExc_SystemError, "missing method receiver");
        return 0;
    }
    return borrow_input(fb_frame->receiver);
}
FbRef fb_module(void) {
    return borrow_input(fb_frame->module);
}
int32_t fb_check_signals(void) {
    return PyErr_CheckSignals();
}

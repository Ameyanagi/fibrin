#include "frame.h"

/* The TLS stack keeps recursive calls independent. Disjoint ranges make
 * stale handles fail validation even on another thread or after re-entry. */
_Thread_local FbFrame *fb_frame;
#define FB_STRIDE (UINT64_C(1) << 24)
static _Atomic uint64_t next_base = FB_STRIDE;

void fb_begin(FbFrame *f, PyObject *module) {
    *f = (FbFrame){.parent = fb_frame,
                   .module = module,
                   .capacity = 16,
                   .base = atomic_fetch_add_explicit(&next_base, FB_STRIDE, memory_order_relaxed)};
    f->objects = f->small;
    fb_frame = f;
}

FbRef fb_keep(PyObject *o) {
    if (!o) return 0;
    FbFrame *f = fb_frame;
    if (!f || f->used == FB_STRIDE - 1) {
        Py_DECREF(o);
        PyErr_SetString(PyExc_RuntimeError, "Fibrin call frame exhausted");
        return 0;
    }
    if (f->used == f->capacity) {
        size_t capacity = f->capacity * 2;
        PyObject **items = PyMem_Malloc(capacity * sizeof(*items));
        if (!items) {
            Py_DECREF(o);
            PyErr_NoMemory();
            return 0;
        }
        memcpy(items, f->objects, f->used * sizeof(*items));
        if (f->objects != f->small) PyMem_Free(f->objects);
        f->capacity = capacity;
        f->objects = items;
    }
    f->objects[f->used++] = o;
    return f->base + f->used;
}

PyObject *fb_lookup(FbRef ref) {
    FbFrame *f = fb_frame;
    if (!f || ref - f->base - 1 >= f->used) {
        if (f && f->borrowed_links) {
            PyObject *key = PyLong_FromUnsignedLongLong(ref);
            if (!key) return NULL;
            PyObject *value = PyDict_GetItemWithError(f->borrowed_links, key);
            Py_DECREF(key);
            if (value || PyErr_Occurred()) return value;
        }
        PyErr_SetString(PyExc_ReferenceError, "Python object belongs to a different Fibrin call");
        return NULL;
    }
    return f->objects[ref - f->base - 1];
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
    fb_trap();
    PyObject *value = NULL;
    if (!PyErr_Occurred()) {
        if (result)
            value = Py_XNewRef(fb_lookup(result));
        else
            PyErr_SetString(PyExc_RuntimeError, "Blood returned no result or exception");
    }

    PyObject *type, *error, *tb;
    PyErr_Fetch(&type, &error, &tb);
    if (f->guard) atomic_store_explicit(&f->guard->busy, false, memory_order_release);
    if (f->snapshot) atomic_store_explicit(&f->snapshot->busy, false, memory_order_release);
    fb_frame = f->parent;
    Py_XDECREF(f->pending_links);
    Py_XDECREF(f->borrowed_links);
    while (f->used)
        Py_DECREF(f->objects[--f->used]);
    if (f->objects != f->small) PyMem_Free(f->objects);
    PyErr_Restore(type, error, tb);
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
    PyObject *name = PyUnicode_FromStringAndSize((const char *)text, (Py_ssize_t)len);
    if (!name) return NULL;
    PyObject *kind = PyObject_GetAttr(fb_frame->module, name);
    if (!kind && PyErr_ExceptionMatches(PyExc_AttributeError)) {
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
    return fb_keep(Py_NewRef(fb_frame->args[i]));
}
FbRef fb_receiver(void) {
    if (!fb_frame->receiver) {
        PyErr_SetString(PyExc_SystemError, "missing method receiver");
        return 0;
    }
    return fb_keep(Py_NewRef(fb_frame->receiver));
}
FbRef fb_module(void) {
    return fb_keep(Py_NewRef(fb_frame->module));
}
int32_t fb_check_signals(void) {
    return PyErr_CheckSignals();
}

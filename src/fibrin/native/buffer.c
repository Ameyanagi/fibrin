#include "frame.h"

#define FB_VIEW "fibrin.buffer"

/* Keep each Py_buffer at a stable address. Some exporters point shape or
 * strides at fields inside the Py_buffer itself. The original exporter may
 * differ from view.obj (notably for Python-level __buffer__ methods). */
typedef struct {
    Py_buffer initial;
    Py_buffer *active;
    PyObject *source;
} FbBuffer;

static void release(FbBuffer *b) {
    Py_buffer *v = b->active;
    b->active = NULL;
    if (v) {
        PyBuffer_Release(v);
        if (v != &b->initial) PyMem_Free(v);
    }
    Py_CLEAR(b->source);
}

static void release_view(PyObject *capsule) {
    FbBuffer *b = PyCapsule_GetPointer(capsule, FB_VIEW);
    if (b) {
        release(b);
        PyMem_Free(b);
    }
}

static int acquire(PyObject *o, Py_buffer *v, bool writable) {
    if (PyObject_GetBuffer(o, v, writable ? PyBUF_FULL : PyBUF_FULL_RO) < 0) return -1;
    if (v->len < 0 || (v->len && !v->buf) || v->itemsize <= 0 || v->ndim < 0 ||
        v->ndim > PyBUF_MAX_NDIM || (v->ndim && !v->shape) || (writable && v->readonly)) {
        PyBuffer_Release(v);
        PyErr_SetString(PyExc_BufferError, "invalid buffer export");
        return -1;
    }
    for (int i = 0; i < v->ndim; i++) {
        if (v->shape[i] < 0) {
            PyBuffer_Release(v);
            PyErr_SetString(PyExc_BufferError, "invalid buffer shape");
            return -1;
        }
    }
    return 0;
}

FbRef fb_buffer(FbRef ref, bool writable) {
    PyObject *o = fb_lookup(ref);
    if (!o) return 0;
    FbBuffer *b = PyMem_Calloc(1, sizeof(*b));
    if (!b) {
        PyErr_NoMemory();
        return 0;
    }
    if (acquire(o, &b->initial, writable) < 0) {
        PyMem_Free(b);
        return 0;
    }
    b->active = &b->initial;
    if (!writable) b->source = Py_NewRef(o);
    PyObject *capsule = PyCapsule_New(b, FB_VIEW, release_view);
    if (!capsule) {
        release(b);
        PyMem_Free(b);
    }
    return fb_keep(capsule);
}

static FbBuffer *lookup_buffer(FbRef ref) {
    PyObject *capsule = fb_lookup(ref);
    return capsule ? PyCapsule_GetPointer(capsule, FB_VIEW) : NULL;
}

int32_t fb_buffer_release(FbRef ref) {
    FbBuffer *b = lookup_buffer(ref);
    if (!b) return -1;
    release(b);
    return 0;
}

static const char *format(const Py_buffer *v) {
    return v->format ? v->format : "B";
}

static bool same_layout(const Py_buffer *a, const Py_buffer *b) {
    if (a->len != b->len || a->ndim != b->ndim || a->itemsize != b->itemsize ||
        strcmp(format(a), format(b)) != 0 || !!a->strides != !!b->strides ||
        !!a->suboffsets != !!b->suboffsets)
        return false;
    for (int i = 0; i < a->ndim; i++) {
        if (a->shape[i] != b->shape[i] || (a->strides && a->strides[i] != b->strides[i]) ||
            (a->suboffsets && a->suboffsets[i] != b->suboffsets[i]))
            return false;
    }
    return true;
}

Py_buffer *fb_view(FbRef ref, bool writable) {
    FbBuffer *b = lookup_buffer(ref);
    if (!b) return NULL;
    if (!b->active) {
        PyErr_SetString(PyExc_ReferenceError, "released Fibrin buffer");
        return NULL;
    }
    if (writable && b->source) {
        /* An implicit Buffer argument starts as a reader. Ask for write
         * access before the first mutation. Keep the initial export live
         * until the writer has supplied an equivalent layout. */
        Py_buffer *v = PyMem_Malloc(sizeof(*v));
        if (!v) {
            PyErr_NoMemory();
            return NULL;
        }
        if (acquire(b->source, v, true) < 0) {
            PyMem_Free(v);
            return NULL;
        }
        if (!same_layout(b->active, v)) {
            PyBuffer_Release(v);
            PyMem_Free(v);
            PyErr_SetString(PyExc_BufferError, "buffer layout changed on writable export");
            return NULL;
        }
        b->active = v;
        PyBuffer_Release(&b->initial);
        Py_CLEAR(b->source);
    }
    return b->active;
}

int64_t fb_buffer_info(FbRef ref, uint64_t field, uint64_t dim) {
    Py_buffer *view = fb_view(ref, false);
    if (!view) return -1;
    switch (field) {
    case 0:
        return view->len;
    case 1:
        return view->itemsize;
    case 2:
        return view->ndim;
    case 3:
        return view->readonly;
    case 4:
        return PyBuffer_IsContiguous(view, 'C');
    case 5:
        if (dim < (uint64_t)view->ndim) return view->shape[dim];
        break;
    case 6:
        return PyBuffer_IsContiguous(view, 'F');
    }
    PyErr_SetString(PyExc_IndexError, "invalid buffer dimension");
    return -1;
}

int32_t fb_buffer_stride(FbRef ref, uint64_t dim, int64_t *out) {
    Py_buffer *view = fb_view(ref, false);
    if (!view) return -1;
    if (dim >= (uint64_t)view->ndim || !view->strides) {
        PyErr_SetString(PyExc_BufferError, "missing buffer stride");
        return -1;
    }
    *out = view->strides[dim];
    return 0;
}

FbRef fb_buffer_format(FbRef ref) {
    Py_buffer *view = fb_view(ref, false);
    return view ? fb_keep(PyUnicode_FromString(format(view))) : 0;
}

static Py_buffer *span(FbRef ref, uint64_t off, size_t n, bool write) {
    Py_buffer *v = fb_view(ref, write);
    if (!v) return NULL;
    if (!PyBuffer_IsContiguous(v, 'C')) {
        PyErr_SetString(PyExc_BufferError, "byte access requires a C-contiguous buffer");
        return NULL;
    }
    if (off > (uint64_t)v->len || n > (uint64_t)v->len - off) {
        PyErr_SetString(PyExc_IndexError, "buffer access outside the exported range");
        return NULL;
    }
    return v;
}

int32_t fb_buffer_read(FbRef ref, uint64_t off, uint8_t *out, size_t n) {
    Py_buffer *v = span(ref, off, n, false);
    if (!v) return -1;
    if (n) {
        PyObject *owner = fb_buffer_owner(v->obj);
        if (!owner) return -1;
        FB_BEGIN_ACCESS(owner);
        memcpy(out, (const uint8_t *)v->buf + off, n);
        FB_END_ACCESS();
        Py_DECREF(owner);
    }
    return 0;
}

int32_t fb_buffer_write(FbRef ref, uint64_t off, const uint8_t *data, size_t n) {
    Py_buffer *v = span(ref, off, n, true);
    if (!v) return -1;
    if (n) {
        PyObject *owner = fb_buffer_owner(v->obj);
        if (!owner) return -1;
        FB_BEGIN_ACCESS(owner);
        memcpy((uint8_t *)v->buf + off, data, n);
        FB_END_ACCESS();
        Py_DECREF(owner);
    }
    return 0;
}

int32_t fb_buffer_copy(FbRef ref, uint8_t *out, size_t n) {
    Py_buffer *v = fb_view(ref, false);
    if (!v) return -1;
    if ((size_t)v->len != n) {
        PyErr_SetString(PyExc_BufferError, "incorrect buffer copy length");
        return -1;
    }
    if (!n) return 0;
    PyObject *owner = fb_buffer_owner(v->obj);
    if (!owner) return -1;
    int status;
    FB_BEGIN_ACCESS(owner);
    status = PyBuffer_ToContiguous(out, v, v->len, 'C');
    FB_END_ACCESS();
    Py_DECREF(owner);
    return status;
}

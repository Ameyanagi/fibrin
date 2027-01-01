#include "frame.h"

#define FB_VIEW "fibrin.buffer"

static void release_view(PyObject *capsule) {
    Py_buffer *view = PyCapsule_GetPointer(capsule, FB_VIEW);
    if (view) {
        PyBuffer_Release(view);
        PyMem_Free(view);
    }
}

FbRef fb_buffer(FbRef ref) {
    PyObject *o = fb_lookup(ref);
    if (!o) return 0;
    Py_buffer *view = PyMem_Malloc(sizeof(*view));
    if (!view) {
        PyErr_NoMemory();
        return 0;
    }
    if (PyObject_GetBuffer(o, view, PyBUF_FULL_RO) < 0) {
        PyMem_Free(view);
        return 0;
    }
    PyObject *capsule = PyCapsule_New(view, FB_VIEW, release_view);
    if (!capsule) {
        PyBuffer_Release(view);
        PyMem_Free(view);
    }
    return fb_keep(capsule);
}

static Py_buffer *lookup_view(FbRef ref) {
    PyObject *capsule = fb_lookup(ref);
    return capsule ? PyCapsule_GetPointer(capsule, FB_VIEW) : NULL;
}

int64_t fb_buffer_info(FbRef ref, uint64_t field, uint64_t dim) {
    Py_buffer *view = lookup_view(ref);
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
        if (dim < (uint64_t)view->ndim && view->shape) return view->shape[dim];
        break;
    case 6:
        if (dim < (uint64_t)view->ndim && view->strides) return view->strides[dim];
        break;
    }
    PyErr_SetString(PyExc_IndexError, "invalid buffer dimension");
    return -1;
}

FbRef fb_buffer_format(FbRef ref) {
    Py_buffer *view = lookup_view(ref);
    return view ? fb_keep(PyUnicode_FromString(view->format ? view->format : "B")) : 0;
}

static Py_buffer *span(FbRef ref, uint64_t off, size_t n) {
    Py_buffer *v = lookup_view(ref);
    if (!v) return NULL;
    if (!PyBuffer_IsContiguous(v, 'C')) {
        PyErr_SetString(PyExc_BufferError, "byte access requires a C-contiguous buffer");
        return NULL;
    }
    if (v->len < 0 || off > (uint64_t)v->len || n > (uint64_t)v->len - off) {
        PyErr_SetString(PyExc_IndexError, "buffer access outside the exported range");
        return NULL;
    }
    return v;
}

int32_t fb_buffer_read(FbRef ref, uint64_t off, uint8_t *out, size_t n) {
    Py_buffer *v = span(ref, off, n);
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
    Py_buffer *v = span(ref, off, n);
    if (!v) return -1;
    if (v->readonly) {
        PyErr_SetString(PyExc_BufferError, "buffer is read-only");
        return -1;
    }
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

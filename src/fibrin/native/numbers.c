#include "frame.h"

/* Scalar and bulk conversions accept the same Python protocols. In
 * particular, integer conversion uses __index__ and rejects bool. */
static int read_i64(PyObject *o, int64_t *out) {
    if (PyBool_Check(o)) {
        PyErr_SetString(PyExc_TypeError, "expected an integer, got bool");
        return -1;
    }
    *out = PyLong_AsLongLong(o);
    return *out == -1 && PyErr_Occurred() ? -1 : 0;
}

static int read_u64(PyObject *o, uint64_t *out) {
    if (PyBool_Check(o)) {
        PyErr_SetString(PyExc_TypeError, "expected an integer, got bool");
        return -1;
    }
    if (PyLong_Check(o)) {
        *out = PyLong_AsUnsignedLongLong(o);
    } else {
        PyObject *index = PyNumber_Index(o);
        if (!index) return -1;
        *out = PyLong_AsUnsignedLongLong(index);
        Py_DECREF(index);
    }
    return *out == UINT64_MAX && PyErr_Occurred() ? -1 : 0;
}

static int read_f64(PyObject *o, double *out) {
    *out = PyFloat_AsDouble(o);
    return *out == -1.0 && PyErr_Occurred() ? -1 : 0;
}

/* Only reserve from known builtins. Do not invoke user length hints or
 * trust that even a builtin list stays the same size during conversion. */
uint64_t fb_numeric_capacity(FbRef ref) {
    PyObject *o = fb_lookup(ref);
    if (!o || !(PyList_CheckExact(o) || PyTuple_CheckExact(o) || PyRange_Check(o))) return 0;
    Py_ssize_t n = PyObject_Length(o);
    if (n < 0) {
        /* The length of a range need not fit in Py_ssize_t. */
        PyErr_Clear();
        return 0;
    }
    return n > 2097152 ? 2097152 : (uint64_t)n;
}

/* Consume at most one chunk and release each input before advancing.
 * Neither side of this loop allocates an entry per element in FbFrame. */
#define FB_NUMBERS(name, type, make)                                                               \
    FbRef fb_##name(type x) {                                                                      \
        return fb_keep(make(x));                                                                   \
    }                                                                                              \
    int32_t fb_as_##name(FbRef ref, type *out) {                                                   \
        PyObject *o = fb_lookup(ref);                                                              \
        return o ? read_##name(o, out) : -1;                                                       \
    }                                                                                              \
    int64_t fb_read_##name##s(FbRef ref, type *out, size_t count) {                                \
        PyObject *it = fb_lookup(ref);                                                             \
        if (!it) return -1;                                                                        \
        if (!PyIter_Check(it)) {                                                                   \
            PyErr_SetString(PyExc_TypeError, "expected an iterator");                              \
            return -1;                                                                             \
        }                                                                                          \
        for (size_t i = 0; i < count; i++) {                                                       \
            PyObject *item = PyIter_Next(it);                                                      \
            if (!item) return PyErr_Occurred() ? -1 : (int64_t)i;                                  \
            int status = read_##name(item, out + i);                                               \
            Py_DECREF(item);                                                                       \
            if (status < 0) return -1;                                                             \
        }                                                                                          \
        return (int64_t)count;                                                                     \
    }                                                                                              \
    FbRef fb_list_##name(const type *values, size_t count) {                                       \
        if (count > PY_SSIZE_T_MAX) {                                                              \
            PyErr_NoMemory();                                                                      \
            return 0;                                                                              \
        }                                                                                          \
        PyObject *list = PyList_New((Py_ssize_t)count);                                            \
        if (!list) return 0;                                                                       \
        for (size_t i = 0; i < count; i++) {                                                       \
            PyObject *item = make(values[i]);                                                      \
            if (!item || PyList_SetItem(list, (Py_ssize_t)i, item) < 0) {                          \
                Py_DECREF(list);                                                                   \
                return 0;                                                                          \
            }                                                                                      \
        }                                                                                          \
        return fb_keep(list);                                                                      \
    }

FB_NUMBERS(i64, int64_t, PyLong_FromLongLong)
FB_NUMBERS(u64, uint64_t, PyLong_FromUnsignedLongLong)
FB_NUMBERS(f64, double, PyFloat_FromDouble)

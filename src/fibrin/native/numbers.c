#include "frame.h"
#include <float.h>
#include <math.h>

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

static int read_bool(PyObject *o, bool *out) {
    if (!PyBool_Check(o)) {
        PyErr_SetString(PyExc_TypeError, "expected bool");
        return -1;
    }
    *out = o == Py_True;
    return 0;
}

int32_t fb_as_bool(FbRef ref) {
    PyObject *o = fb_lookup(ref);
    bool value;
    return o && read_bool(o, &value) == 0 ? (int32_t)value : -1;
}

static int read_complex(PyObject *o, FbComplex *out) {
    if (PyUnicode_Check(o)) {
        PyErr_SetString(PyExc_TypeError, "expected a complex number");
        return -1;
    }
    /* Convert once. Reading both parts of a user-defined __complex__
     * separately could call it twice and mix different values. */
    PyObject *converted = NULL;
    if (!PyComplex_CheckExact(o)) {
        converted = PyObject_CallFunctionObjArgs((PyObject *)&PyComplex_Type, o, NULL);
        if (!converted) return -1;
        o = converted;
    }
    out->real = PyComplex_RealAsDouble(o);
    out->imag = PyComplex_ImagAsDouble(o);
    Py_XDECREF(converted);
    return PyErr_Occurred() ? -1 : 0;
}

int32_t fb_as_complex(FbRef ref, FbComplex *out) {
    PyObject *o = fb_lookup(ref);
    return o ? read_complex(o, out) : -1;
}

FbRef fb_complex(double real, double imag) {
    return fb_keep(PyComplex_FromDoubles(real, imag));
}

static PyObject *make_complex(FbComplex value) {
    return PyComplex_FromDoubles(value.real, value.imag);
}

#define FB_NARROW(name, type, wide, reader, fits)                                                  \
    static int read_##name(PyObject *o, type *out) {                                               \
        wide v;                                                                                    \
        if (reader(o, &v) < 0) return -1;                                                          \
        if (!(fits)) {                                                                             \
            PyErr_SetString(PyExc_OverflowError, "integer outside " #name " range");               \
            return -1;                                                                             \
        }                                                                                          \
        *out = (type)v;                                                                            \
        return 0;                                                                                  \
    }

FB_NARROW(i8, int8_t, int64_t, read_i64, v >= INT8_MIN && v <= INT8_MAX)
FB_NARROW(i16, int16_t, int64_t, read_i64, v >= INT16_MIN && v <= INT16_MAX)
FB_NARROW(i32, int32_t, int64_t, read_i64, v >= INT32_MIN && v <= INT32_MAX)
FB_NARROW(u8, uint8_t, uint64_t, read_u64, v <= UINT8_MAX)
FB_NARROW(u16, uint16_t, uint64_t, read_u64, v <= UINT16_MAX)
FB_NARROW(u32, uint32_t, uint64_t, read_u64, v <= UINT32_MAX)

int fb_check_f32(double v) {
    if (isfinite(v) && fabs(v) > FLT_MAX) {
        PyErr_SetString(PyExc_OverflowError, "float outside f32 range");
        return -1;
    }
    return 0;
}

static int read_f32(PyObject *o, float *out) {
    double v;
    if (read_f64(o, &v) < 0 || fb_check_f32(v) < 0) return -1;
    *out = (float)v;
    return 0;
}

/* Convert scalars before passing any pointers into a service-free kernel.
 * User-defined __index__ and __float__ can safely reenter Python here. */
int fb_number(size_t arg, const char *dtype, FbNumber *out) {
    if (!fb_provided(arg)) {
        PyErr_SetString(PyExc_SystemError, "missing bound scalar");
        return -1;
    }
    PyObject *o = fb_frame->args[arg];
    int bits = (dtype[1] - '0') * 8;
    switch (dtype[0]) {
    case 'i':
        if (read_i64(o, &out->i) < 0) return -1;
        if (bits == 64 ||
            (out->i >= -(INT64_C(1) << (bits - 1)) && out->i < (INT64_C(1) << (bits - 1))))
            return 0;
        break;
    case 'u':
        if (read_u64(o, &out->u) < 0) return -1;
        if (bits == 64 || out->u < (UINT64_C(1) << bits)) return 0;
        break;
    case 'b':
        return read_bool(o, &out->b);
    case 'c':
        return read_complex(o, &out->c);
    case 'f':
        if (read_f64(o, &out->f) < 0) return -1;
        if (bits == 64 || !isfinite(out->f) || fabs(out->f) <= FLT_MAX) return 0;
        break;
    }
    PyErr_Format(PyExc_OverflowError, "value outside %c%d range", dtype[0], bits);
    return -1;
}

/* Tuples keep their elements alive. Borrow from a list only while the
 * GIL protects it. Subclasses always retain their own iteration behavior. */
static bool numeric_sequence(PyObject *o) {
#if !defined(Py_GIL_DISABLED) && !defined(Py_TARGET_ABI3T)
    if (PyList_CheckExact(o)) return true;
#endif
    return PyTuple_CheckExact(o);
}

FbRef fb_numeric_source(FbRef ref) {
    PyObject *o = fb_lookup(ref);
    if (!o) return 0;
    return numeric_sequence(o) ? ref : fb_keep(PyObject_GetIter(o));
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

#define FB_SCALAR(name, type, make)                                                                \
    FbRef fb_##name(type x) {                                                                      \
        return fb_keep(make(x));                                                                   \
    }                                                                                              \
    int32_t fb_as_##name(FbRef ref, type *out) {                                                   \
        PyObject *o = fb_lookup(ref);                                                              \
        return o ? read_##name(o, out) : -1;                                                       \
    }

FB_SCALAR(i64, int64_t, PyLong_FromLongLong)
FB_SCALAR(u64, uint64_t, PyLong_FromUnsignedLongLong)
FB_SCALAR(f64, double, PyFloat_FromDouble)

/* No per-element frame entries. Exact numeric inputs cannot invoke Python.
 * A conversion hook, or its destructor, can resize the list. Retain that
 * item during conversion and read the new length before advancing. */
#define FB_NUMBERS(name, type, make, exact)                                                        \
    int64_t fb_read_##name(FbRef ref, uint64_t start, type *out, size_t count) {                   \
        PyObject *it = fb_lookup(ref);                                                             \
        if (!it) return -1;                                                                        \
        if (numeric_sequence(it)) {                                                                \
            bool list = PyList_CheckExact(it);                                                     \
            Py_ssize_t n = PyObject_Length(it);                                                    \
            if (n < 0) return -1;                                                                  \
            size_t i = 0;                                                                          \
            for (; i < count && start < (uint64_t)n; i++, start++) {                               \
                PyObject *item = list ? PyList_GetItem(it, (Py_ssize_t)start)                      \
                                      : PyTuple_GetItem(it, (Py_ssize_t)start);                    \
                if (!item) return -1;                                                              \
                if (list && !exact(item)) {                                                        \
                    Py_INCREF(item);                                                               \
                    int status = read_##name(item, out + i);                                       \
                    Py_DECREF(item);                                                               \
                    if (status < 0) return -1;                                                     \
                    n = PyList_Size(it);                                                           \
                } else if (read_##name(item, out + i) < 0) {                                       \
                    return -1;                                                                     \
                }                                                                                  \
            }                                                                                      \
            return (int64_t)i;                                                                     \
        }                                                                                          \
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

FB_NUMBERS(i8, int8_t, PyLong_FromLong, PyLong_CheckExact)
FB_NUMBERS(i16, int16_t, PyLong_FromLong, PyLong_CheckExact)
FB_NUMBERS(i32, int32_t, PyLong_FromLong, PyLong_CheckExact)
FB_NUMBERS(i64, int64_t, PyLong_FromLongLong, PyLong_CheckExact)
FB_NUMBERS(u8, uint8_t, PyLong_FromUnsignedLong, PyLong_CheckExact)
FB_NUMBERS(u16, uint16_t, PyLong_FromUnsignedLong, PyLong_CheckExact)
FB_NUMBERS(u32, uint32_t, PyLong_FromUnsignedLong, PyLong_CheckExact)
FB_NUMBERS(u64, uint64_t, PyLong_FromUnsignedLongLong, PyLong_CheckExact)
FB_NUMBERS(f32, float, PyFloat_FromDouble, PyFloat_CheckExact)
FB_NUMBERS(f64, double, PyFloat_FromDouble, PyFloat_CheckExact)
FB_NUMBERS(bool, bool, PyBool_FromLong, PyBool_Check)
FB_NUMBERS(complex, FbComplex, make_complex, PyComplex_CheckExact)

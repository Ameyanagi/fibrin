#include "frame.h"

/* All input tokens are checked before use. The only FFI values with a
 * pointer representation are compiler-managed slices for the duration
 * of a single synchronous call. */
FbRef fb_none(void) {
    return fb_keep(Py_NewRef(Py_None));
}
FbRef fb_bool(bool n) {
    return fb_keep(PyBool_FromLong(n));
}
FbRef fb_i64(int64_t n) {
    return fb_keep(PyLong_FromLongLong(n));
}
FbRef fb_u64(uint64_t n) {
    return fb_keep(PyLong_FromUnsignedLongLong(n));
}
FbRef fb_f64(double n) {
    return fb_keep(PyFloat_FromDouble(n));
}
FbRef fb_string(const uint8_t *s, size_t n) {
    return fb_keep(PyUnicode_FromStringAndSize((const char *)s, (Py_ssize_t)n));
}
FbRef fb_bytes(const uint8_t *s, size_t n) {
    return fb_keep(PyBytes_FromStringAndSize((const char *)s, (Py_ssize_t)n));
}
int32_t fb_is_none(FbRef ref) {
    PyObject *o = fb_lookup(ref);
    return o ? o == Py_None : -1;
}
int32_t fb_as_bool(FbRef ref) {
    PyObject *o = fb_lookup(ref);
    if (!o) return -1;
    if (PyBool_Check(o)) return o == Py_True;
    PyErr_SetString(PyExc_TypeError, "expected bool");
    return -1;
}
static PyObject *integer(FbRef ref) {
    PyObject *o = fb_lookup(ref);
    if (!o) return NULL;
    if (PyBool_Check(o)) {
        PyErr_SetString(PyExc_TypeError, "expected an integer, got bool");
        return NULL;
    }
    return PyNumber_Index(o);
}
int32_t fb_as_i64(FbRef ref, int64_t *out) {
    PyObject *o = integer(ref);
    if (!o) return -1;
    *out = PyLong_AsLongLong(o);
    Py_DECREF(o);
    return PyErr_Occurred() ? -1 : 0;
}
int32_t fb_as_u64(FbRef ref, uint64_t *out) {
    PyObject *o = integer(ref);
    if (!o) return -1;
    *out = PyLong_AsUnsignedLongLong(o);
    Py_DECREF(o);
    return PyErr_Occurred() ? -1 : 0;
}
int32_t fb_as_f64(FbRef ref, double *out) {
    PyObject *o = fb_lookup(ref);
    if (!o) return -1;
    *out = PyFloat_AsDouble(o);
    return PyErr_Occurred() ? -1 : 0;
}

int64_t fb_data(FbRef ref, bool binary, uint8_t *out, size_t capacity) {
    PyObject *o = fb_lookup(ref);
    if (!o) return -1;
    if (!binary) {
        if (!PyUnicode_Check(o)) {
            PyErr_SetString(PyExc_TypeError, "expected str");
            return -1;
        }
        Py_ssize_t n;
        const char *data = PyUnicode_AsUTF8AndSize(o, &n);
        if (!data) return -1;
        if (capacity && capacity == (size_t)n) memcpy(out, data, capacity);
        return n;
    }
    Py_buffer view;
    if (PyObject_GetBuffer(o, &view, PyBUF_FULL_RO) < 0) return -1;
    Py_ssize_t n = view.len;
    if (capacity && capacity == (size_t)n) {
        PyObject *owner = fb_buffer_owner(view.obj);
        if (!owner) {
            PyBuffer_Release(&view);
            return -1;
        }
        FB_BEGIN_ACCESS(owner);
        if (PyBuffer_ToContiguous(out, &view, n, 'C') < 0) n = -1;
        FB_END_ACCESS();
        Py_DECREF(owner);
    }
    PyBuffer_Release(&view);
    return n;
}

int32_t fb_truth(FbRef ref) {
    PyObject *o = fb_lookup(ref);
    return o ? PyObject_IsTrue(o) : -1;
}
int32_t fb_identical(FbRef a, FbRef b) {
    PyObject *x = fb_lookup(a), *y = fb_lookup(b);
    return x && y ? x == y : -1;
}
int64_t fb_len(FbRef ref) {
    PyObject *o = fb_lookup(ref);
    return o ? PyObject_Length(o) : -1;
}
FbRef fb_display(FbRef ref, bool repr) {
    PyObject *o = fb_lookup(ref);
    return o ? fb_keep(repr ? PyObject_Repr(o) : PyObject_Str(o)) : 0;
}
FbRef fb_import(const uint8_t *s, size_t len) {
    PyObject *name = PyUnicode_FromStringAndSize((const char *)s, (Py_ssize_t)len);
    if (!name) return 0;
    PyObject *module = PyImport_Import(name);
    Py_DECREF(name);
    return fb_keep(module);
}
FbRef fb_getattr(FbRef ref, const uint8_t *s, size_t len) {
    PyObject *o = fb_lookup(ref);
    if (!o) return 0;
    PyObject *name = PyUnicode_FromStringAndSize((const char *)s, (Py_ssize_t)len);
    if (!name) return 0;
    PyObject *value = PyObject_GetAttr(o, name);
    Py_DECREF(name);
    return fb_keep(value);
}
int32_t fb_setattr(FbRef ref, const uint8_t *s, size_t len, FbRef val) {
    PyObject *o = fb_lookup(ref), *v = val ? fb_lookup(val) : NULL;
    if (!o || (val && !v)) return -1;
    PyObject *name = PyUnicode_FromStringAndSize((const char *)s, (Py_ssize_t)len);
    if (!name) return -1;
    int rc = PyObject_SetAttr(o, name, v);
    Py_DECREF(name);
    return rc;
}
FbRef fb_getitem(FbRef ref, FbRef key) {
    PyObject *o = fb_lookup(ref), *k = fb_lookup(key);
    return o && k ? fb_keep(PyObject_GetItem(o, k)) : 0;
}
FbRef fb_item_at(FbRef ref, int64_t index) {
    PyObject *o = fb_lookup(ref);
    if (!o) return 0;
    if (PyTuple_CheckExact(o) && index >= 0)
        return fb_keep(Py_XNewRef(PyTuple_GetItem(o, (Py_ssize_t)index)));
    PyObject *key = PyLong_FromLongLong(index);
    if (!key) return 0;
    PyObject *value = PyObject_GetItem(o, key);
    Py_DECREF(key);
    return fb_keep(value);
}
int32_t fb_is_tuple(FbRef ref) {
    PyObject *o = fb_lookup(ref);
    return o ? PyTuple_Check(o) : -1;
}
int32_t fb_is_instance(FbRef ref, FbRef cls) {
    PyObject *o = fb_lookup(ref), *type = fb_lookup(cls);
    return o && type ? PyObject_IsInstance(o, type) : -1;
}
int32_t fb_is_callable(FbRef ref) {
    PyObject *o = fb_lookup(ref);
    return o ? PyCallable_Check(o) : -1;
}
int32_t fb_setitem(FbRef ref, FbRef key, FbRef val) {
    PyObject *o = fb_lookup(ref), *k = fb_lookup(key), *v = val ? fb_lookup(val) : NULL;
    if (!o || !k || (val && !v)) return -1;
    return val ? PyObject_SetItem(o, k, v) : PyObject_DelItem(o, k);
}
static PyObject *sequence(const FbRef *items, size_t n, bool tuple) {
    PyObject *seq = tuple ? PyTuple_New((Py_ssize_t)n) : PyList_New((Py_ssize_t)n);
    if (!seq) return NULL;
    for (size_t i = 0; i < n; i++) {
        PyObject *item = fb_lookup(items[i]);
        if (!item || (tuple ? PyTuple_SetItem(seq, i, Py_NewRef(item))
                            : PyList_SetItem(seq, i, Py_NewRef(item))) < 0) {
            Py_DECREF(seq);
            return NULL;
        }
    }
    return seq;
}
FbRef fb_sequence(const FbRef *items, size_t n, bool tuple) {
    return fb_keep(sequence(items, n, tuple));
}
FbRef fb_dict(void) {
    return fb_keep(PyDict_New());
}
int32_t fb_append(FbRef ref, FbRef val) {
    PyObject *o = fb_lookup(ref), *v = fb_lookup(val);
    if (!o || !v) return -1;
    if (!PyList_Check(o)) {
        PyErr_SetString(PyExc_TypeError, "append requires a list");
        return -1;
    }
    return PyList_Append(o, v);
}
FbRef fb_call(FbRef ref, const FbRef *items, size_t n, FbRef kwargs) {
    PyObject *o = fb_lookup(ref), *kw = kwargs ? fb_lookup(kwargs) : NULL;
    if (!o || (kwargs && !kw)) return 0;
    if (kw && !PyDict_Check(kw)) {
        PyErr_SetString(PyExc_TypeError, "keyword arguments must be a dict");
        return 0;
    }
    if (!kw && !n) return fb_keep(PyObject_CallNoArgs(o));
#if !defined(Py_LIMITED_API) || Py_LIMITED_API + 0 >= 0x030c0000
    if (!kw && n <= 8) {
        PyObject *stack[8];
        for (size_t i = 0; i < n; i++) {
            stack[i] = fb_lookup(items[i]);
            if (!stack[i]) return 0;
        }
        return fb_keep(PyObject_Vectorcall(o, stack, n, NULL));
    }
#endif
    PyObject *args = sequence(items, n, true);
    if (!args) return 0;
    PyObject *keywords = kw ? PyDict_Copy(kw) : NULL;
    PyObject *result = (!kw || keywords) ? PyObject_Call(o, args, keywords) : NULL;
    Py_XDECREF(keywords);
    Py_DECREF(args);
    return fb_keep(result);
}
FbRef fb_iter(FbRef ref) {
    PyObject *o = fb_lookup(ref);
    return o ? fb_keep(PyObject_GetIter(o)) : 0;
}
FbRef fb_keys(FbRef ref) {
    PyObject *o = fb_lookup(ref);
    if (!o) return 0;
    /* PyMapping_Check also accepts lists, tuples and other sequences. */
    if (!PyDict_Check(o)) {
        PyObject *abc = PyImport_ImportModule("collections.abc");
        if (!abc) return 0;
        PyObject *mapping = PyObject_GetAttrString(abc, "Mapping");
        Py_DECREF(abc);
        if (!mapping) return 0;
        int ok = PyObject_IsInstance(o, mapping);
        Py_DECREF(mapping);
        if (ok <= 0) {
            if (!ok) PyErr_SetString(PyExc_TypeError, "expected a mapping");
            return 0;
        }
    }
    return fb_keep(PyObject_GetIter(o));
}
int32_t fb_next(FbRef ref, FbRef *out) {
    PyObject *o = fb_lookup(ref);
    if (!o) return -1;
    if (!PyIter_Check(o)) {
        PyErr_SetString(PyExc_TypeError, "expected an iterator");
        return -1;
    }
    *out = fb_keep(PyIter_Next(o));
    return PyErr_Occurred() ? -1 : 0;
}
int32_t fb_compare(FbRef a, FbRef b, int32_t op) {
    PyObject *x = fb_lookup(a), *y = fb_lookup(b);
    if (!x || !y) return -1;
    if (op < Py_LT || op > Py_GE) {
        PyErr_SetString(PyExc_ValueError, "invalid comparison");
        return -1;
    }
    return PyObject_RichCompareBool(x, y, op);
}

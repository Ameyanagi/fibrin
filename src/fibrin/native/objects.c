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
int64_t fb_text(FbRef ref, uint8_t *out, size_t capacity) {
    PyObject *o = fb_lookup(ref);
    if (!o) return -1;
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

/* Reuse short names so CPython's type cache sees the same string object.
 * Cache only exact strings, never resolved descriptors or their owners. */
PyObject *fb_attribute_name(const uint8_t *s, size_t len) {
    FbState *state = fb_frame->state;
    if (!state || !len || len > 64)
        return PyUnicode_FromStringAndSize((const char *)s, (Py_ssize_t)len);
    size_t index = (len + 3 * s[0] + s[len - 1]) % FB_NAME_SLOTS;
    PyObject **slot = &state->names[index];
    PyObject *cached;
    FB_BEGIN_ACCESS(fb_frame->module);
    cached = Py_XNewRef(*slot);
    FB_END_ACCESS();
    if (cached) {
        Py_ssize_t n;
        const char *text = PyUnicode_AsUTF8AndSize(cached, &n);
        if (!text) {
            Py_DECREF(cached);
            return NULL;
        }
        if ((size_t)n == len && !memcmp(text, s, len)) return cached;
        Py_DECREF(cached);
    }
    PyObject *name = PyUnicode_FromStringAndSize((const char *)s, (Py_ssize_t)len);
    if (!name) return NULL;
    FB_BEGIN_ACCESS(fb_frame->module);
    cached = *slot;
    *slot = Py_NewRef(name);
    FB_END_ACCESS();
    Py_XDECREF(cached);
    return name;
}

FbRef fb_getattr(FbRef ref, const uint8_t *s, size_t len) {
    PyObject *o = fb_lookup(ref);
    if (!o) return 0;
    PyObject *name = fb_attribute_name(s, len);
    if (!name) return 0;
    PyObject *value = PyObject_GetAttr(o, name);
    Py_DECREF(name);
    return fb_keep(value);
}
int32_t fb_setattr(FbRef ref, const uint8_t *s, size_t len, FbRef val) {
    PyObject *o = fb_lookup(ref), *v = val ? fb_lookup(val) : NULL;
    if (!o || (val && !v)) return -1;
    PyObject *name = fb_attribute_name(s, len);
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
/* Mirrors @repr(C) py.Object. Borrow the Blood slice for this call only. */
typedef struct {
    FbRef id;
} FbObject;

static PyObject *sequence(const FbObject *items, size_t n, bool tuple) {
    PyObject *seq = tuple ? PyTuple_New((Py_ssize_t)n) : PyList_New((Py_ssize_t)n);
    if (!seq) return NULL;
    for (size_t i = 0; i < n; i++) {
        PyObject *item = fb_lookup(items[i].id);
        if (!item || (tuple ? PyTuple_SetItem(seq, i, Py_NewRef(item))
                            : PyList_SetItem(seq, i, Py_NewRef(item))) < 0) {
            Py_DECREF(seq);
            return NULL;
        }
    }
    return seq;
}
FbRef fb_sequence(const FbObject *items, size_t n, bool tuple) {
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
static PyObject *invoke_object(PyObject *o, PyObject *name, const FbObject *items, size_t n,
                               FbRef kwargs) {
    PyObject *kw = kwargs ? fb_lookup(kwargs) : NULL;
    if (kwargs && !kw) return NULL;
    if (kw && !PyDict_Check(kw)) {
        PyErr_SetString(PyExc_TypeError, "keyword arguments must be a dict");
        return NULL;
    }
    if (!name && !kw && !n) return PyObject_CallNoArgs(o);
#if !defined(Py_LIMITED_API) || Py_LIMITED_API + 0 >= 0x030c0000
    if (!kw && n <= 8) {
        PyObject *stack[9];
        stack[0] = o;
        for (size_t i = 0; i < n; i++) {
            stack[i + 1] = fb_lookup(items[i].id);
            if (!stack[i + 1]) return NULL;
        }
        if (name) return PyObject_VectorcallMethod(name, stack, n + 1, NULL);
        return PyObject_Vectorcall(o, stack + 1, n | PY_VECTORCALL_ARGUMENTS_OFFSET, NULL);
    }
#endif
    PyObject *args = sequence(items, n, true);
    if (!args) return NULL;
    PyObject *method = name ? PyObject_GetAttr(o, name) : NULL;
    if (name && !method) {
        Py_DECREF(args);
        return NULL;
    }
    PyObject *keywords = kw ? PyDict_Copy(kw) : NULL;
    PyObject *result = NULL;
    if (!kw || keywords) result = PyObject_Call(name ? method : o, args, keywords);
    Py_XDECREF(method);
    Py_XDECREF(keywords);
    Py_DECREF(args);
    return result;
}
FbRef fb_call(FbRef ref, const FbObject *items, size_t n, FbRef kwargs) {
    PyObject *o = fb_lookup(ref);
    return o ? fb_keep(invoke_object(o, NULL, items, n, kwargs)) : 0;
}
FbRef fb_call_method(FbRef ref, const uint8_t *s, size_t len, const FbObject *items, size_t n,
                     FbRef kwargs) {
    PyObject *o = fb_lookup(ref);
    if (!o) return 0;
    PyObject *name = fb_attribute_name(s, len);
    if (!name) return 0;
    PyObject *result = invoke_object(o, name, items, n, kwargs);
    Py_DECREF(name);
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

#include "module.h"

/* Caller owns *rest and *extras. All other slots borrow from args and kwargs.
 * Bind the full Python signature, including positional-only names captured by
 * **kwargs, before any user-supplied converter is allowed to run. */
static int bind(const FbCall *call, PyObject *args, PyObject *kwargs, PyObject **out,
                PyObject **rest, PyObject **extras) {
    Py_ssize_t total = args ? PyTuple_Size(args) : 0;
    if (total < 0) return -1;
    Py_ssize_t pos = 0;
    for (size_t i = 0; i < call->count; i++) {
        const FbParam *p = &call->params[i];
        switch (p->kind) {
        case FB_NORMAL:
        case FB_POS_ONLY:
            if (pos < total) out[i] = PyTuple_GetItem(args, pos++);
            break;
        case FB_VARARGS:
            *rest = args ? PyTuple_GetSlice(args, pos, total) : PyTuple_New(0);
            if (!*rest) return -1;
            out[i] = *rest;
            pos = total;
            break;
        case FB_VARKW:
            *extras = PyDict_New();
            if (!*extras) return -1;
            out[i] = *extras;
            break;
        case FB_KW_ONLY:
            break;
        }
    }
    if (pos < total) {
        PyErr_Format(PyExc_TypeError, "%s() accepts at most %zd positional arguments (%zd given)",
                     call->name, pos, total);
        return -1;
    }
    PyObject *key, *value;
    Py_ssize_t cursor = 0;
    while (kwargs && PyDict_Next(kwargs, &cursor, &key, &value)) {
        if (!PyUnicode_Check(key)) {
            PyErr_SetString(PyExc_TypeError, "keywords must be strings");
            return -1;
        }
        size_t i = 0;
        for (; i < call->count; i++) {
            const FbParam *p = &call->params[i];
            if (p->kind != FB_NORMAL && p->kind != FB_KW_ONLY) continue;
            if (PyUnicode_CompareWithASCIIString(key, p->name) != 0) {
                if (PyErr_Occurred()) return -1;
                continue;
            }
            if (out[i]) {
                PyErr_Format(PyExc_TypeError, "%s() got multiple values for argument '%s'",
                             call->name, p->name);
                return -1;
            }
            out[i] = value;
            break;
        }
        if (i == call->count) {
            if (!*extras) {
                PyErr_Format(PyExc_TypeError, "%s() got an unexpected keyword argument '%U'",
                             call->name, key);
                return -1;
            }
            if (PyDict_SetItem(*extras, key, value) < 0) return -1;
        }
    }
    for (size_t i = 0; i < call->count; i++) {
        const FbParam *p = &call->params[i];
        if (!out[i] && p->required) {
            PyErr_Format(PyExc_TypeError, "%s() missing required argument '%s'", call->name,
                         p->name);
            return -1;
        }
    }
    return 0;
}

PyObject *fb_invoke(const FbCall *call, PyObject *module, PyObject *self, PyObject *requested_type,
                    PyObject *args, PyObject *kwargs) {
    if (!module) return NULL;
    if (Py_EnterRecursiveCall(" while calling Blood")) return NULL;
    PyObject *local[16] = {0}, *rest = NULL, *extras = NULL, *result = NULL;
    PyObject **bound = local;
    if (call->count > 16) {
        bound = PyMem_Calloc(call->count, sizeof(*bound));
        if (!bound) {
            PyErr_NoMemory();
            goto done;
        }
    }
    if (bind(call, args, kwargs, bound, &rest, &extras) < 0) goto done;
    FbFrame frame;
    fb_begin(&frame, module);
    frame.args = bound;
    frame.nargs = call->count;
    frame.state = PyModule_GetState(module);
    frame.receiver = self;
    frame.requested_type = requested_type;
    result = fb_finish(&frame, call->entry());
done:
    if (bound != local) PyMem_Free(bound);
    Py_XDECREF(rest);
    Py_XDECREF(extras);
    Py_LeaveRecursiveCall();
    return result;
}

PyObject *fb_method(const FbCall *call, PyModuleDef *def, PyObject *self, PyObject *args,
                    PyObject *kwargs) {
    PyObject *module = fb_owner(Py_TYPE(self), def);
    return fb_invoke(call, module, self, NULL, args, kwargs);
}

PyObject *fb_method_one(const FbCall *call, PyModuleDef *def, PyObject *self, PyObject *arg) {
    PyObject *args = PyTuple_Pack(1, arg);
    if (!args) return NULL;
    PyObject *res = fb_method(call, def, self, args, NULL);
    Py_DECREF(args);
    return res;
}

int fb_method_set(const FbCall *call, PyModuleDef *def, PyObject *self, PyObject *key,
                  PyObject *value) {
    if (!value && !key) {
        PyErr_SetString(PyExc_AttributeError, "cannot delete this attribute");
        return -1;
    }
    PyObject *args =
        key && value ? PyTuple_Pack(2, key, value) : PyTuple_Pack(1, key ? key : value);
    if (!args) return -1;
    PyObject *res = fb_method(call, def, self, args, NULL);
    Py_DECREF(args);
    if (!res) return -1;
    Py_DECREF(res);
    return 0;
}

Py_ssize_t fb_length(PyObject *value) {
    if (!value) return -1;
    Py_ssize_t n = PyLong_AsSsize_t(value);
    Py_DECREF(value);
    if (n < 0 && !PyErr_Occurred())
        PyErr_SetString(PyExc_ValueError, "__len__ must be non-negative");
    return n < 0 ? -1 : n;
}

int fb_boolean(PyObject *value) {
    if (!value) return -1;
    int b = PyObject_IsTrue(value);
    Py_DECREF(value);
    return b;
}

Py_hash_t fb_hash(PyObject *value) {
    if (!value) return -1;
    Py_hash_t h = PyObject_Hash(value);
    Py_DECREF(value);
    return h;
}

PyObject *fb_async(PyMethodDef *sync, PyObject *self, PyObject *args, PyObject *kwargs) {
    PyObject *mod = PyImport_ImportModule("asyncio");
    if (!mod) return NULL;
    PyObject *run = PyObject_GetAttrString(mod, "to_thread");
    Py_DECREF(mod);
    if (!run) return NULL;
    PyObject *target = PyCFunction_NewEx(sync, self, NULL);
    PyObject *head = target ? PyTuple_Pack(1, target) : NULL;
    Py_XDECREF(target);
    PyObject *all = head ? PySequence_Concat(head, args) : NULL;
    Py_XDECREF(head);
    PyObject *out = all ? PyObject_Call(run, all, kwargs) : NULL;
    Py_XDECREF(all);
    Py_DECREF(run);
    return out;
}

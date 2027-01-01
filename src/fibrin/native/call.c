#include "module.h"

/* Caller owns *rest and *extras. All other slots borrow from args and kwargs.
 * Bind the full Python signature, including positional-only names captured by
 * **kwargs, before any user-supplied converter is allowed to run. */
static int bind(const FbCall *call, PyObject *args, PyObject *kwargs, PyObject *const *stack,
                Py_ssize_t total, PyObject *names, PyObject **out, PyObject **rest,
                PyObject **extras) {
    if (args) total = PyTuple_Size(args);
    if (total < 0) return -1;
    Py_ssize_t pos = 0;
    for (size_t i = 0; i < call->count; i++) {
        const FbParam *p = &call->params[i];
        switch (p->kind) {
        case FB_NORMAL:
        case FB_POS_ONLY:
            if (pos < total) {
                out[i] = args ? PyTuple_GetItem(args, pos) : stack[pos];
                pos++;
            }
            break;
        case FB_VARARGS:
            *rest = args ? PyTuple_GetSlice(args, pos, total) : PyTuple_New(total - pos);
            if (!*rest) return -1;
            if (!args) {
                for (Py_ssize_t j = pos; j < total; j++)
                    if (PyTuple_SetItem(*rest, j - pos, Py_NewRef(stack[j])) < 0) return -1;
            }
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
    Py_ssize_t named = names ? PyTuple_Size(names) : 0;
    if (named < 0) return -1;
    while (kwargs ? PyDict_Next(kwargs, &cursor, &key, &value) : cursor < named) {
        if (!kwargs) {
            key = PyTuple_GetItem(names, cursor);
            value = stack[total + cursor++];
        }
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

static PyObject *execute(const FbCall *call, PyObject *module, PyObject *self, PyObject *requested,
                         PyObject *const *values, size_t count) {
    FbFrame frame;
    if (fb_begin(&frame, module, PyModule_GetState(module)) < 0) return NULL;
    frame.args = values;
    frame.nargs = count;
    frame.receiver = self;
    frame.requested_type = requested;
    PyObject *result = fb_finish(&frame, call->entry());
    /* Errors raised by the implementation must not become NotImplemented. */
    if (!result && frame.converting_operand &&
        (PyErr_ExceptionMatches(PyExc_TypeError) || PyErr_ExceptionMatches(PyExc_OverflowError))) {
        PyErr_Clear();
        result = Py_NewRef(Py_NotImplemented);
    }
    return result;
}

static PyObject *invoke(const FbCall *call, PyObject *module, PyObject *self,
                        PyObject *requested_type, PyObject *args, PyObject *kwargs,
                        PyObject *const *stack, Py_ssize_t argc, PyObject *names) {
    if (!module) return NULL;
    if (Py_EnterRecursiveCall(" while calling Blood")) return NULL;
    PyObject *local[16] = {0}, *rest = NULL, *extras = NULL, *result = NULL;
    /* PyDict_Next borrows the values. An unshared snapshot keeps them
     * alive even if a converter calls Python or another thread runs. */
    PyObject *keywords = kwargs ? PyDict_Copy(kwargs) : NULL;
    PyObject **bound = local;
    if (kwargs && !keywords) goto done;
    if (call->count > 16) {
        bound = PyMem_Calloc(call->count, sizeof(*bound));
        if (!bound) {
            PyErr_NoMemory();
            goto done;
        }
    }
    if (bind(call, args, keywords, stack, argc, names, bound, &rest, &extras) < 0) goto done;
    result = execute(call, module, self, requested_type, bound, call->count);
done:
    if (bound != local) PyMem_Free(bound);
    Py_XDECREF(rest);
    Py_XDECREF(extras);
    Py_XDECREF(keywords);
    Py_LeaveRecursiveCall();
    return result;
}

PyObject *fb_invoke(const FbCall *call, PyObject *module, PyObject *self, PyObject *requested_type,
                    PyObject *args, PyObject *kwargs) {
    return invoke(call, module, self, requested_type, args, kwargs, NULL, 0, NULL);
}

/* CPython owns the argument vector until return. Pass ordinary positional
 * calls directly to the adapter without building a tuple, dict or bound array. */
PyObject *fb_fast(const FbCall *call, PyObject *module, PyObject *self, PyObject *const *args,
                  Py_ssize_t argc, PyObject *names) {
    if (!module) return NULL;
    if (!names && (size_t)argc >= call->direct_min && (size_t)argc <= call->count) {
        if (Py_EnterRecursiveCall(" while calling Blood")) return NULL;
        PyObject *result = execute(call, module, self, NULL, args, (size_t)argc);
        Py_LeaveRecursiveCall();
        return result;
    }
    return invoke(call, module, self, NULL, NULL, NULL, args, argc, names);
}

PyObject *fb_fast_method(const FbCall *call, FbDefinition *def, PyTypeObject *type, PyObject *self,
                         PyObject *const *args, Py_ssize_t argc, PyObject *names) {
    PyObject *module = fb_owner(type, def);
    if (!module) return NULL;
    PyObject *result = fb_fast(call, module, self, args, argc, names);
    Py_DECREF(module);
    return result;
}

PyObject *fb_class_invoke(const FbCall *call, FbDefinition *def, PyTypeObject *cls,
                          PyObject *receiver, PyObject *requested, PyObject *args,
                          PyObject *kwargs) {
    PyObject *module = fb_owner(cls, def);
    if (!module) return NULL;
    PyObject *result = fb_invoke(call, module, receiver, requested, args, kwargs);
    Py_DECREF(module);
    return result;
}

PyObject *fb_method(const FbCall *call, FbDefinition *def, PyObject *self, PyObject *args,
                    PyObject *kwargs) {
    return fb_class_invoke(call, def, Py_TYPE(self), self, NULL, args, kwargs);
}

PyObject *fb_method_one(const FbCall *call, FbDefinition *def, PyObject *self, PyObject *arg) {
    return fb_fast_method(call, def, Py_TYPE(self), self, &arg, 1, NULL);
}

int fb_method_set(const FbCall *call, FbDefinition *def, PyObject *self, PyObject *key,
                  PyObject *value) {
    if (!value && !key) {
        PyErr_SetString(PyExc_AttributeError, "cannot delete this attribute");
        return -1;
    }
    PyObject *args[] = {key ? key : value, value};
    PyObject *res =
        fb_fast_method(call, def, Py_TYPE(self), self, args, key && value ? 2 : 1, NULL);
    if (!res) return -1;
    Py_DECREF(res);
    return 0;
}

/* Both operands arrive in their original order, even when CPython calls
 * the right operand's slot. Verify the concrete receiver before dispatch. */
static int is_receiver(PyObject *o, FbDefinition *def, size_t tag) {
    PyObject *m = fb_owner(Py_TYPE(o), def);
    if (!m) {
        if (!PyErr_ExceptionMatches(PyExc_TypeError)) return -1;
        PyErr_Clear();
        return 0;
    }
    FbState *state = PyModule_GetState(m);
    int matches = state && tag < state->count && state->types[tag].type &&
                  PyObject_TypeCheck(o, (PyTypeObject *)state->types[tag].type);
    Py_DECREF(m);
    return matches;
}

PyObject *fb_binary(FbDefinition *def, size_t tag, const FbCall *left, const FbCall *right,
                    PyObject *a, PyObject *b, PyObject *modulus) {
    int matches = is_receiver(a, def, tag);
    if (matches < 0) return NULL;
    const FbCall *call = matches ? left : right;
    if (!call) Py_RETURN_NOTIMPLEMENTED;
    PyObject *self = matches ? a : b;
    PyObject *other = matches ? b : a;
    if (!matches) {
        int valid = is_receiver(self, def, tag);
        if (valid < 0) return NULL;
        if (!valid) Py_RETURN_NOTIMPLEMENTED;
    }
    if (!modulus || modulus == Py_None) return fb_method_one(call, def, self, other);
    if (call->count < 2) Py_RETURN_NOTIMPLEMENTED;
    PyObject *args[] = {other, modulus};
    return fb_fast_method(call, def, Py_TYPE(self), self, args, 2, NULL);
}

PyObject *fb_comparison(FbDefinition *def, const FbCall *const *calls, PyObject *a, PyObject *b,
                        int op) {
    if (op < Py_LT || op > Py_GE) Py_RETURN_NOTIMPLEMENTED;
    if (calls[op]) return fb_method_one(calls[op], def, a, b);
    if (op != Py_NE || !calls[Py_EQ]) Py_RETURN_NOTIMPLEMENTED;
    PyObject *eq = fb_method_one(calls[Py_EQ], def, a, b);
    if (!eq || eq == Py_NotImplemented) return eq;
    int truth = PyObject_IsTrue(eq);
    Py_DECREF(eq);
    return truth < 0 ? NULL : PyBool_FromLong(!truth);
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
    if (!PyLong_Check(value)) {
        Py_DECREF(value);
        PyErr_SetString(PyExc_TypeError, "__hash__ must return an int");
        return -1;
    }
    Py_hash_t h = PyLong_AsSsize_t(value);
    if (h == -1 && PyErr_ExceptionMatches(PyExc_OverflowError)) {
        PyErr_Clear();
        h = PyObject_Hash(value);
    } else if (h == -1 && !PyErr_Occurred()) {
        h = -2;
    }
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

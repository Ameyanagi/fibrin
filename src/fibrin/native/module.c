#include "module.h"

/* Resolve ownership through the defining module, even if a subclass lives
 * in a different Python package. The caller owns the returned reference. */
PyObject *fb_owner(PyTypeObject *type, FbDefinition *def) {
#if defined(Py_TARGET_ABI3T)
    return PyType_GetModuleByToken(type, def);
#elif !defined(Py_LIMITED_API) || Py_LIMITED_API + 0 >= 0x030d0000
    return Py_XNewRef(PyType_GetModuleByDef(type, def));
#else
    PyObject *module = PyType_GetModule(type);
    if (module && PyModule_GetDef(module) == def) return Py_NewRef(module);
    if (PyErr_Occurred() && !PyErr_ExceptionMatches(PyExc_TypeError)) return NULL;
    PyErr_Clear();
    PyObject *mro = PyObject_GetAttrString((PyObject *)type, "__mro__");
    if (!mro) return NULL;
    module = NULL;
    if (PyTuple_Check(mro)) {
        Py_ssize_t n = PyTuple_Size(mro);
        for (Py_ssize_t i = 1; i < n; i++) {
            PyObject *base = PyTuple_GetItem(mro, i);
            if (!PyType_Check(base) || !PyType_IsSubtype(type, (PyTypeObject *)base)) continue;
            PyObject *owner = PyType_GetModule((PyTypeObject *)base);
            if (owner && PyModule_GetDef(owner) == def) {
                module = Py_NewRef(owner);
                break;
            }
            if (PyErr_Occurred() && !PyErr_ExceptionMatches(PyExc_TypeError)) break;
            PyErr_Clear();
        }
    }
    Py_DECREF(mro);
    if (!module && !PyErr_Occurred()) PyErr_SetString(PyExc_TypeError, "expected a Fibrin class");
    return module;
#endif
}

static PyObject *make_enum(PyObject *m, const FbTypeSpec *spec) {
    PyObject *enums = PyImport_ImportModule("enum");
    if (!enums) return NULL;
    PyObject *base = PyObject_GetAttrString(enums, spec->int_enum ? "IntEnum" : "Enum");
    Py_DECREF(enums);
    if (!base) return NULL;
    PyObject *type = PyObject_CallFunction(base, "ss", spec->name, spec->members);
    Py_DECREF(base);
    if (!type) return NULL;
    PyObject *module = PyModule_GetNameObject(m);
    if (!module || PyObject_SetAttrString(type, "__module__", module) < 0) Py_CLEAR(type);
    Py_XDECREF(module);
    if (type && spec->doc && *spec->doc) {
        PyObject *doc = PyUnicode_FromString(spec->doc);
        if (!doc || PyObject_SetAttrString(type, "__doc__", doc) < 0) Py_CLEAR(type);
        Py_XDECREF(doc);
    }
    return type;
}

static int add_static(PyObject *module, PyObject *type, PyMethodDef *def) {
    PyObject *name = PyModule_GetNameObject(module);
    if (!name) return -1;
    PyObject *method = PyCFunction_NewEx(def, module, name);
    Py_DECREF(name);
    if (!method) return -1;
    PyObject *builtins = PyImport_ImportModule("builtins");
    PyObject *decorator = builtins ? PyObject_GetAttrString(builtins, "staticmethod") : NULL;
    Py_XDECREF(builtins);
    PyObject *value = decorator ? PyObject_CallFunctionObjArgs(decorator, method, NULL) : NULL;
    Py_XDECREF(decorator);
    Py_DECREF(method);
    if (!value) return -1;
    int rc = PyObject_SetAttrString(type, def->ml_name, value);
    Py_DECREF(value);
    return rc;
}

static int add_match_args(PyObject *type, const char *names, bool defaults) {
    PyObject *text = PyUnicode_FromString(names);
    if (!text) return -1;
    PyObject *parts = PyUnicode_Split(text, NULL, -1);
    Py_DECREF(text);
    if (!parts) return -1;
    PyObject *args = PyList_AsTuple(parts);
    Py_DECREF(parts);
    if (!args) return -1;
    if (defaults) {
        /* A Python-created exception has a message but no Blood payload. */
        for (Py_ssize_t i = 0; i < PyTuple_Size(args); i++) {
            if (PyObject_SetAttr(type, PyTuple_GetItem(args, i), Py_None) < 0) {
                Py_DECREF(args);
                return -1;
            }
        }
    }
    int rc = PyObject_SetAttrString(type, "__match_args__", args);
    Py_DECREF(args);
    return rc;
}

static int publish_variant(PyObject *parent, PyObject *type, const char *member) {
    PyObject *name = PyObject_GetAttrString(parent, "__qualname__");
    PyObject *qualname = name ? PyUnicode_FromFormat("%U.%s", name, member) : NULL;
    Py_XDECREF(name);
    if (!qualname) return -1;
    int rc = PyObject_SetAttrString(type, "__qualname__", qualname);
    Py_DECREF(qualname);
    return rc < 0 ? -1 : PyObject_SetAttrString(parent, member, type);
}

static int register_error(PyObject *m, const FbException *spec) {
    PyObject *owner = spec->nested ? Py_NewRef(m) : PyImport_ImportModule("builtins");
    if (!owner) return -1;
    PyObject *base = PyObject_GetAttrString(owner, spec->base);
    Py_DECREF(owner);
    if (!base) return -1;
    const char *module = PyModule_GetName(m);
    PyObject *name = module ? PyUnicode_FromFormat("%s.%s", module, spec->name) : NULL;
    const char *qualified = name ? PyUnicode_AsUTF8AndSize(name, NULL) : NULL;
    PyObject *cls = qualified ? PyErr_NewExceptionWithDoc(qualified, spec->doc, base, NULL) : NULL;
    Py_XDECREF(name);
    int rc = -1;
    if (cls && (!spec->fields || add_match_args(cls, spec->fields, true) == 0)) {
        rc = spec->nested ? publish_variant(base, cls, spec->name)
                          : PyModule_AddObjectRef(m, spec->name, cls);
    }
    Py_XDECREF(cls);
    Py_DECREF(base);
    return rc;
}

/* A data-carrying enum has a non-instantiable base and a native subtype
 * per variant. Nested names keep inspect, pickle and pattern matching in
 * agreement. The base has no payload, each subtype owns its own pool. */
static PyObject *make_variant(PyObject *module, const FbTypeSpec *spec, PyObject *parent) {
    PyObject *bases = PyTuple_Pack(1, parent);
    if (!bases) return NULL;
    PyObject *type = PyType_FromModuleAndSpec(module, spec->spec, bases);
    Py_DECREF(bases);
    if (!type) return NULL;
    if (publish_variant(parent, type, spec->name) < 0) Py_CLEAR(type);
    return type;
}

int fb_module_exec(PyObject *m, const FbModule *module) {
    FbState *state = PyModule_GetState(m);
    if (!state) return -1;
    if (state->types) return 0;
    state->greenlet_name = PyUnicode_InternFromString("greenlet._greenlet");
    if (!state->greenlet_name) return -1;
    state->types = PyMem_Calloc(module->type_count + 1, sizeof(FbType));
    if (!state->types) {
        PyErr_NoMemory();
        return -1;
    }
    state->count = module->type_count;
    if (PyModule_AddStringConstant(m, "__version__", module->version) < 0) return -1;
    for (const FbException *error = module->exceptions; error && error->name; error++)
        if (register_error(m, error) < 0) return -1;
    for (size_t i = 0; i < state->count; i++) {
        const FbTypeSpec *spec = &module->types[i];
        PyObject *type;
        if (spec->parent >= 0) {
            if ((size_t)spec->parent >= i || !spec->spec) {
                PyErr_SetString(PyExc_SystemError, "invalid Fibrin variant definition");
                return -1;
            }
            type = make_variant(m, spec, state->types[spec->parent].type);
        } else {
            type = spec->spec ? PyType_FromModuleAndSpec(m, spec->spec, NULL) : make_enum(m, spec);
        }
        if (!type) return -1;
        state->types[i] = (FbType){type, spec->drop, 0, spec->parent};
        if (spec->create) {
            state->types[i].pool = spec->create();
            if (!state->types[i].pool) {
                fb_trap();
                if (!PyErr_Occurred()) PyErr_NoMemory();
                return -1;
            }
        }
        if (spec->parent < 0 && PyModule_AddObjectRef(m, spec->name, type) < 0) return -1;
        if (spec->match_args && add_match_args(type, spec->match_args, false) < 0) return -1;
        for (PyMethodDef *method = spec->statics; method && method->ml_name; method++)
            if (add_static(m, type, method) < 0) return -1;
    }
    for (const FbConstant *c = module->constants; c && c->name; c++) {
        PyObject *value = fb_invoke(c->call, m, NULL, NULL, NULL, NULL);
        if (!value) return -1;
        int rc = c->owner < 0 ? PyModule_AddObjectRef(m, c->name, value)
                              : PyObject_SetAttrString(state->types[c->owner].type, c->name, value);
        Py_DECREF(value);
        if (rc < 0) return -1;
    }
    if (module->init) {
        PyObject *result = fb_invoke(module->init, m, NULL, NULL, NULL, NULL);
        if (!result) return -1;
        Py_DECREF(result);
    }
    return 0;
}

int fb_module_traverse(PyObject *module, visitproc visit, void *arg) {
#if PY_VERSION_HEX >= 0x030f0000 && (!defined(Py_LIMITED_API) || Py_LIMITED_API + 0 >= 0x030f0000)
    FbState *state = PyModule_GetState_DuringGC(module);
#else
    FbState *state = PyModule_GetState(module);
#endif
    if (state) {
        Py_VISIT(state->greenlet_name);
        for (size_t i = 0; i < state->count; i++)
            Py_VISIT(state->types[i].type);
    }
    return 0;
}

int fb_module_clear(PyObject *module) {
    FbState *state = PyModule_GetState(module);
    if (state) {
        Py_CLEAR(state->greenlet_name);
        for (size_t i = 0; i < state->count; i++)
            Py_CLEAR(state->types[i].type);
    }
    return 0;
}

void fb_module_free(void *module) {
    FbState *state = PyModule_GetState((PyObject *)module);
    if (state) {
        fb_module_clear((PyObject *)module);
        /* Exact strings cannot participate in cycles. Keep the mutable
         * cache out of GC traversal and release it once at module teardown. */
        for (size_t i = 0; i < FB_NAME_SLOTS; i++)
            Py_CLEAR(state->names[i]);
        for (size_t i = 0; i < state->count; i++) {
            FbType *cls = &state->types[i];
            if (cls->pool && cls->drop) cls->drop(cls->pool, 0);
        }
        PyMem_Free(state->types);
        state->types = NULL;
        state->count = 0;
    }
}

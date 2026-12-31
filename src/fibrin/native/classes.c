#include "frame.h"

static FbType *type_at(uint64_t tag) {
    FbState *state = fb_frame->state;
    if (!state || tag >= state->count || !state->types[tag].type) {
        PyErr_SetString(PyExc_RuntimeError, "unavailable Fibrin type");
        return NULL;
    }
    return &state->types[tag];
}

uint64_t fb_pool(uint64_t tag) {
    FbType *cls = type_at(tag);
    if (!cls) return 0;
    if (!cls->pool) PyErr_SetString(PyExc_TypeError, "expected a native class");
    return cls->pool;
}

FbRef fb_type(uint64_t tag) {
    FbType *cls = type_at(tag);
    return cls ? fb_keep(Py_NewRef(cls->type)) : 0;
}

/* Py_TYPE checks the actual type. Python's __class__ override must never
 * persuade us to read a native payload from a regular Python object. */
uint64_t fb_native(FbRef ref, uint64_t tag, bool guard) {
    FbType *cls = type_at(tag);
    if (!cls) return 0;
    PyObject *o = fb_lookup(ref);
    if (!o) return 0;
    if (!cls->drop || !PyObject_TypeCheck(o, (PyTypeObject *)cls->type)) {
        PyErr_Format(PyExc_TypeError, "expected an instance of %R", cls->type);
        return 0;
    }
    FbInstance *instance = (FbInstance *)o;
    if (!instance->handle || instance->drop != cls->drop || instance->pool != cls->pool) {
        PyErr_SetString(PyExc_RuntimeError, "uninitialized native instance");
        return 0;
    }
    if (fb_frame->guard == instance) return instance->handle;
    if (guard) {
        if (fb_frame->guard ||
            atomic_exchange_explicit(&instance->busy, true, memory_order_acquire)) {
            PyErr_SetString(PyExc_RuntimeError, "Blood instance is already borrowed");
            return 0;
        }
        fb_frame->guard = instance;
    } else if (atomic_load_explicit(&instance->busy, memory_order_acquire)) {
        PyErr_SetString(PyExc_RuntimeError, "Blood instance is already borrowed");
        return 0;
    }
    return instance->handle;
}

FbRef fb_instance(uint64_t tag, uint64_t handle) {
    FbType *cls = type_at(tag);
    if (!cls) return 0;
    if (!cls->drop || !handle) {
        PyErr_SetString(PyExc_TypeError, "invalid native instance");
        return 0;
    }
    PyTypeObject *type = (PyTypeObject *)cls->type;
    PyTypeObject *requested = (PyTypeObject *)fb_frame->requested_type;
    if (requested && PyType_IsSubtype(requested, type)) type = requested;
    FbInstance *obj = (FbInstance *)PyType_GenericAlloc(type, 0);
    if (!obj) return 0;
    /* Publish the payload only once the frame owns the object. If allocation
     * fails Blood retains responsibility for dropping the box. */
    FbRef token = fb_keep((PyObject *)obj);
    if (token) {
        atomic_init(&obj->busy, false);
        obj->pool = cls->pool;
        obj->handle = handle;
        obj->drop = cls->drop;
    }
    return token;
}

void fb_instance_dealloc(PyObject *self) {
    FbInstance *obj = (FbInstance *)self;
    PyTypeObject *type = Py_TYPE(self);
    if (obj->drop && obj->handle) obj->drop(obj->pool, obj->handle);
    freefunc release = (freefunc)PyType_GetSlot(type, Py_tp_free);
    release(self);
    Py_DECREF(type);
}

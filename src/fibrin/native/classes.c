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

/* Only the handles actually stored in a Blood value survive the call.
 * Immutable tuples keep these roots visible to CPython's cycle collector
 * without exposing a mutable handle table through gc.get_referents(). */
static PyObject *capture_links(const uint64_t *refs, size_t count) {
    if (count > PY_SSIZE_T_MAX / 2) return PyErr_NoMemory();
    PyObject *links = PyTuple_New((Py_ssize_t)(count * 2));
    if (!links) return NULL;
    for (size_t i = 0; i < count; i++) {
        PyObject *obj = fb_lookup(refs[i]);
        PyObject *key = obj ? PyLong_FromUnsignedLongLong(refs[i]) : NULL;
        Py_ssize_t n = (Py_ssize_t)(i * 2);
        if (!key || PyTuple_SetItem(links, n, key) < 0 ||
            PyTuple_SetItem(links, n + 1, Py_NewRef(obj)) < 0) {
            Py_DECREF(links);
            return NULL;
        }
    }
    return links;
}

static int borrow_links(PyObject *links) {
    if (!links) return 0;
    FbFrame *f = fb_frame;
    if (!f->borrowed_links) f->borrowed_links = PyDict_New();
    if (!f->borrowed_links) return -1;
    Py_ssize_t n = PyTuple_Size(links);
    for (Py_ssize_t i = 0; i < n; i += 2) {
        PyObject *key = PyTuple_GetItem(links, i);
        PyObject *value = PyTuple_GetItem(links, i + 1);
        if (PyDict_SetItem(f->borrowed_links, key, value) < 0) return -1;
    }
    return 0;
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
    FbInstance **owner = guard ? &fb_frame->guard : &fb_frame->snapshot;
    if (*owner || atomic_exchange_explicit(&instance->busy, true, memory_order_acquire)) {
        PyErr_SetString(PyExc_RuntimeError, "Blood instance is already borrowed");
        return 0;
    }
    *owner = instance;
    if (borrow_links(instance->links) < 0) return 0;
    return instance->handle;
}

void fb_end_snapshot(void) {
    if (fb_frame->snapshot) {
        atomic_store_explicit(&fb_frame->snapshot->busy, false, memory_order_release);
        fb_frame->snapshot = NULL;
    }
}

/* Allocate everything before the Blood value is updated. Once committed,
 * swapping references is infallible and the old objects stay alive until
 * the outer call frame has released its receiver guard. */
int32_t fb_prepare_links(const uint64_t *refs, size_t count) {
    FbFrame *f = fb_frame;
    if (!f->guard) {
        PyErr_SetString(PyExc_RuntimeError, "no active Blood receiver");
        return -1;
    }
    Py_CLEAR(f->pending_links);
    if (!count) return 0;
    f->pending_links = capture_links(refs, count);
    return f->pending_links ? 0 : -1;
}

void fb_commit_links(void) {
    FbFrame *f = fb_frame;
    if (!f->guard) return;
    PyObject *old;
    FB_BEGIN_ACCESS((PyObject *)f->guard);
    old = f->guard->links;
    f->guard->links = f->pending_links;
    f->pending_links = NULL;
    FB_END_ACCESS();
    Py_XDECREF(old);
}

FbRef fb_instance(uint64_t tag, uint64_t handle, const uint64_t *refs, size_t count) {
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
    if (count) {
        obj->links = capture_links(refs, count);
        if (!obj->links) {
            Py_DECREF(obj);
            return 0;
        }
    }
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

static int visit_fields(PyObject *self, visitproc visit, void *arg) {
    Py_VISIT(Py_TYPE(self));
    Py_VISIT(((FbInstance *)self)->links);
    Py_VISIT(((FbInstance *)self)->dict);
    return 0;
}

int fb_instance_traverse(PyObject *self, visitproc visit, void *arg) {
    int rc;
    FB_BEGIN_ACCESS(self);
    rc = visit_fields(self, visit, arg);
    FB_END_ACCESS();
    return rc;
}

int fb_instance_clear(PyObject *self) {
    Py_CLEAR(((FbInstance *)self)->links);
    Py_CLEAR(((FbInstance *)self)->dict);
    return 0;
}

void fb_instance_dealloc(PyObject *self) {
    FbInstance *obj = (FbInstance *)self;
    PyTypeObject *type = Py_TYPE(self);
    PyObject_GC_UnTrack(self);
    if (obj->weakrefs) PyObject_ClearWeakRefs(self);
    fb_instance_clear(self);
    if (obj->drop && obj->handle) obj->drop(obj->pool, obj->handle);
    freefunc release = (freefunc)PyType_GetSlot(type, Py_tp_free);
    release(self);
    Py_DECREF(type);
}

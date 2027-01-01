#include "frame.h"
#include <limits.h>

#ifdef Py_TARGET_ABI3T
/* abi3t makes PyObject opaque. The type owns a block of relative data
 * after its base. A Python subclass may append more of its own storage. */
char fb_instance_token;

static FbInstance *payload(PyObject *o, PyTypeObject *cls) {
    return PyObject_GetTypeData(o, cls);
}

static FbInstance *instance_data(PyObject *o) {
    PyTypeObject *cls = NULL;
    if (PyType_GetBaseByToken(Py_TYPE(o), &fb_instance_token, &cls) != 1) return NULL;
    FbInstance *data = payload(o, cls);
    Py_DECREF(cls);
    return data;
}
#else
static FbInstance *payload(PyObject *o, PyTypeObject *cls) {
    (void)cls;
    return (FbInstance *)o;
}

static FbInstance *instance_data(PyObject *o) {
    return (FbInstance *)o;
}
#endif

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

/* Every variant is final. Check the concrete class against this module's
 * table, without consulting Python's overridable __class__ attribute. */
int64_t fb_variant_tag(FbRef ref, uint64_t parent) {
    FbType *base = type_at(parent);
    if (!base) return -1;
    PyObject *o = fb_lookup(ref);
    if (!o) return -1;
    FbState *state = fb_frame->state;
    for (size_t i = parent + 1; i < state->count; i++) {
        FbType *cls = &state->types[i];
        if (cls->parent == (int)parent && cls->type == (PyObject *)Py_TYPE(o)) return (int64_t)i;
    }
    PyErr_Format(PyExc_TypeError, "expected a variant of %R", base->type);
    return -1;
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

static int index_links(FbFrame *f, PyObject *links) {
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

/* Keep the immutable snapshot alive. Most reads touch no Python fields at
 * all, so avoid rebuilding a dictionary proportional to the receiver. */
static int borrow_links(PyObject *links) {
    FbFrame *f = fb_frame;
    if (!links || links == f->roots) return 0;
    if (!f->roots) {
        f->roots = Py_NewRef(links);
        return 0;
    }
    if (index_links(f, f->roots) < 0) return -1;
    Py_DECREF(f->roots);
    f->roots = Py_NewRef(links);
    return 0;
}

PyObject *fb_lookup_root(FbFrame *f, FbRef ref) {
    if (f->roots) {
        Py_ssize_t n = PyTuple_Size(f->roots);
        if (n > 16) {
            if (index_links(f, f->roots) < 0) return NULL;
            Py_CLEAR(f->roots);
        } else {
            for (Py_ssize_t i = 0; i < n; i += 2) {
                PyObject *key = PyTuple_GetItem(f->roots, i);
                if (PyLong_AsUnsignedLongLong(key) == ref) return PyTuple_GetItem(f->roots, i + 1);
            }
        }
    }
    if (!f->borrowed_links) return NULL;
    PyObject *key = PyLong_FromUnsignedLongLong(ref);
    if (!key) return NULL;
    PyObject *value = PyDict_GetItemWithError(f->borrowed_links, key);
    Py_DECREF(key);
    return value;
}

/* Readers only hold this count until their independent snapshot is ready.
 * Never wait for a writer, which may have called back into Python. */
static bool borrow(FbInstance *instance, bool write) {
    int expected = 0;
    if (write)
        return atomic_compare_exchange_strong_explicit(&instance->borrows, &expected, -1,
                                                       memory_order_acquire, memory_order_relaxed);
    do {
        if (expected < 0 || expected == INT_MAX) return false;
    } while (!atomic_compare_exchange_weak_explicit(&instance->borrows, &expected, expected + 1,
                                                    memory_order_acquire, memory_order_relaxed));
    return true;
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
    FbInstance *instance = payload(o, (PyTypeObject *)cls->type);
    if (!instance) return 0;
    if (!instance->handle || instance->drop != cls->drop || instance->pool != cls->pool) {
        PyErr_SetString(PyExc_RuntimeError, "uninitialized native instance");
        return 0;
    }
    if (fb_frame->guard == instance) return instance->handle;
    FbInstance **owner = guard ? &fb_frame->guard : &fb_frame->snapshot;
    if (*owner || !borrow(instance, guard)) {
        PyErr_SetString(PyExc_RuntimeError, "Blood instance is already borrowed");
        return 0;
    }
    *owner = instance;
    if (guard) fb_frame->guard_object = o;
    if (borrow_links(instance->links) < 0) return 0;
    return instance->handle;
}

void fb_end_snapshot(void) {
    if (fb_frame->snapshot) {
        atomic_fetch_sub_explicit(&fb_frame->snapshot->borrows, 1, memory_order_release);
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
    FB_BEGIN_ACCESS(f->guard_object);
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
    PyObject *self = PyType_GenericAlloc(type, 0);
    if (!self) return 0;
    FbInstance *obj = payload(self, (PyTypeObject *)cls->type);
    if (!obj) {
        Py_DECREF(self);
        return 0;
    }
    if (count) {
        obj->links = capture_links(refs, count);
        if (!obj->links) {
            Py_DECREF(self);
            return 0;
        }
    }
    /* Publish the payload only once the frame owns the object. If allocation
     * fails Blood retains responsibility for dropping the box. */
    FbRef token = fb_keep(self);
    if (token) {
        atomic_init(&obj->borrows, 0);
        obj->pool = cls->pool;
        obj->handle = handle;
        obj->drop = cls->drop;
    }
    return token;
}

int fb_instance_traverse(PyObject *self, visitproc visit, void *arg) {
    Py_VISIT(Py_TYPE(self));
#ifdef Py_TARGET_ABI3T
    PyTypeObject *cls = NULL;
    if (PyType_GetBaseByToken_DuringGC(Py_TYPE(self), &fb_instance_token, &cls) != 1) return 0;
    FbInstance *obj = PyObject_GetTypeData_DuringGC(self, cls);
#else
    FbInstance *obj = (FbInstance *)self;
#endif
    Py_VISIT(obj->links);
    Py_VISIT(obj->dict);
    return 0;
}

static void clear_fields(FbInstance *obj) {
    Py_CLEAR(obj->links);
    Py_CLEAR(obj->dict);
}

int fb_instance_clear(PyObject *self) {
    FbInstance *obj = instance_data(self);
    if (!obj) return -1;
    clear_fields(obj);
    return 0;
}

void fb_instance_dealloc(PyObject *self) {
    PyTypeObject *type = Py_TYPE(self);
    PyObject_GC_UnTrack(self);
    FbInstance *obj = instance_data(self);
    if (obj) {
        if (obj->weakrefs) PyObject_ClearWeakRefs(self);
        clear_fields(obj);
        if (obj->drop && obj->handle) obj->drop(obj->pool, obj->handle);
    }
    freefunc release = (freefunc)PyType_GetSlot(type, Py_tp_free);
    release(self);
    Py_DECREF(type);
}

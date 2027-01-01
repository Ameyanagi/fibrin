#include "frame.h"
#include <limits.h>
#include <stdlib.h>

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

/* Only the handles stored in a Blood value survive the call. A tuple keeps
 * all objects visible to CPython's cycle collector. Its first element is a
 * single token or an immutable packed index ordered by token. Repeated reads
 * borrow the same index, even if a callback publishes an updated instance. */
static FbRef unpack_key(const char *keys, size_t i) {
    FbRef ref;
    memcpy(&ref, keys + i * sizeof(ref), sizeof(ref));
    return ref;
}

static int compare_keys(const void *left, const void *right) {
    FbRef a = unpack_key(left, 0);
    FbRef b = unpack_key(right, 0);
    return (a > b) - (a < b);
}

static PyObject *capture_links(const FbRef *refs, size_t count) {
    if (count > PY_SSIZE_T_MAX / sizeof(*refs)) return PyErr_NoMemory();
    PyObject *links = PyTuple_New((Py_ssize_t)count + 1);
    if (!links) return NULL;
    char *keys = NULL;
    PyObject *index;
    if (count == 1) {
        index = PyLong_FromUnsignedLongLong(refs[0]);
    } else {
        size_t bytes = count * sizeof(*refs);
        index = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)bytes);
        if (index) {
            keys = PyBytes_AsString(index);
            memcpy(keys, refs, bytes);
            /* The common case is objects from a single ordered input. */
            for (size_t i = 1; i < count; i++) {
                if (refs[i] < refs[i - 1]) {
                    qsort(keys, count, sizeof(*refs), compare_keys);
                    break;
                }
            }
        }
    }
    if (!index || PyTuple_SetItem(links, 0, index) < 0) goto error;
    for (size_t i = 0; i < count; i++) {
        PyObject *obj = fb_lookup(keys ? unpack_key(keys, i) : refs[i]);
        if (!obj || PyTuple_SetItem(links, (Py_ssize_t)i + 1, Py_NewRef(obj)) < 0) goto error;
    }
    return links;
error:
    Py_DECREF(links);
    return NULL;
}

static PyObject *lookup_links(PyObject *links, FbRef ref) {
    size_t n = (size_t)PyTuple_Size(links) - 1;
    PyObject *index = PyTuple_GetItem(links, 0);
    if (n == 1) return PyLong_AsUnsignedLongLong(index) == ref ? PyTuple_GetItem(links, 1) : NULL;
    const char *keys = PyBytes_AsString(index);
    FbRef first = unpack_key(keys, 0);
    if (ref < first || ref > unpack_key(keys, n - 1)) return NULL;
    size_t i = (size_t)(ref - first);
    if (i < n && unpack_key(keys, i) == ref) return PyTuple_GetItem(links, (Py_ssize_t)i + 1);
    size_t lo = 0, hi = n;
    while (lo < hi) {
        i = lo + (hi - lo) / 2;
        FbRef current = unpack_key(keys, i);
        if (current == ref) return PyTuple_GetItem(links, (Py_ssize_t)i + 1);
        if (current < ref)
            lo = i + 1;
        else
            hi = i;
    }
    return NULL;
}

/* Keep a few directly borrowed snapshots. For a long sequence of class
 * arguments, index the excess roots together to avoid a linear search in
 * the number of instances on every field access. */
static int borrow_links(PyObject *links) {
    if (!links) return 0;
    FbFrame *f = fb_frame;
    for (size_t i = 0; i < f->nroots; i++) {
        if (f->roots[i] == links) return 0;
    }
    if (f->nroots < FB_INLINE_ROOTS) {
        f->roots[f->nroots++] = Py_NewRef(links);
        return 0;
    }
    if (!f->borrowed_links) f->borrowed_links = PyDict_New();
    if (!f->borrowed_links) return -1;
    Py_ssize_t n = PyTuple_Size(links) - 1;
    PyObject *index = PyTuple_GetItem(links, 0);
    const char *keys = n == 1 ? NULL : PyBytes_AsString(index);
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *key =
            keys ? PyLong_FromUnsignedLongLong(unpack_key(keys, (size_t)i)) : Py_NewRef(index);
        if (!key) return -1;
        int result = PyDict_SetItem(f->borrowed_links, key, PyTuple_GetItem(links, i + 1));
        Py_DECREF(key);
        if (result < 0) return -1;
    }
    return 0;
}

PyObject *fb_lookup_root(FbFrame *f, FbRef ref) {
    for (size_t i = 0; i < f->nroots; i++) {
        PyObject *value = lookup_links(f->roots[i], ref);
        if (value) return value;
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
    if (guard)
        fb_frame->guard_object = Py_NewRef(o);
    else
        fb_frame->snapshot_object = Py_NewRef(o);
    if (borrow_links(instance->links) < 0) return 0;
    return instance->handle;
}

void fb_end_snapshot(void) {
    if (fb_frame->snapshot) {
        atomic_fetch_sub_explicit(&fb_frame->snapshot->borrows, 1, memory_order_release);
        fb_frame->snapshot = NULL;
        Py_CLEAR(fb_frame->snapshot_object);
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

#ifndef FIBRIN_FRAME_H
#define FIBRIN_FRAME_H
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <stdatomic.h>
#include "fibrin_api.h"

/* The 3.11 limited API inlines refcount writes even with newer headers.
 * Use the exported functions so the running interpreter handles immortal
 * objects and debug refcount bookkeeping. Check for NULL inline in the
 * frequent frame cleanup path to skip calls for unused slots. */
#if defined(Py_LIMITED_API) && Py_LIMITED_API < 0x030c0000
#undef Py_NewRef
#undef Py_XNewRef
#undef Py_INCREF
#undef Py_XINCREF
#undef Py_DECREF
#undef Py_XDECREF
#define Py_INCREF(o) Py_IncRef((PyObject *)(o))
#define Py_XINCREF(o) Py_IncRef((PyObject *)(o))
#define Py_DECREF(o) Py_DecRef((PyObject *)(o))
static inline void fb_xdecref(PyObject *o) {
    if (o) Py_DecRef(o);
}
#define Py_XDECREF(o) fb_xdecref((PyObject *)(o))
#endif

/* Keep critical sections local to the native access. Never hold one over
 * an entire Blood function or a callback into arbitrary Python code. */
#if defined(Py_GIL_DISABLED) || defined(Py_TARGET_ABI3T)
#define FB_BEGIN_ACCESS(o) Py_BEGIN_CRITICAL_SECTION(o)
#define FB_END_ACCESS() Py_END_CRITICAL_SECTION()
#else
#define FB_BEGIN_ACCESS(o) {
#define FB_END_ACCESS() }
#endif

/* Pin the exporter over the whole critical section. Two memoryviews can
 * share storage, so the lock belongs to their common owner. */
static inline PyObject *fb_buffer_owner(PyObject *o) {
    if (!o) return Py_NewRef(Py_None);
#if defined(Py_GIL_DISABLED) || defined(Py_TARGET_ABI3T)
    if (PyMemoryView_Check(o)) {
#ifndef Py_LIMITED_API
        PyObject *base = PyMemoryView_GET_BASE(o);
        if (base) return Py_NewRef(base);
#else
        return PyObject_GetAttrString(o, "obj");
#endif
    }
#endif
    return Py_NewRef(o);
}

typedef uint64_t FbRef;
typedef struct {
    double real, imag;
} FbComplex;
typedef struct {
    void *data;
    size_t count, bytes;
    bool writable;
    Py_buffer *view;
    const char *where;
} FbSpan;

typedef struct {
    uint64_t shape[PyBUF_MAX_NDIM], origin, itemsize;
    int64_t strides[PyBUF_MAX_NDIM];
    size_t rank;
} FbLayout;
typedef union {
    int64_t i;
    uint64_t u;
    double f;
    FbComplex c;
    bool b;
} FbNumber;
typedef struct {
    FbRef token;
    PyObject *value;
} FbLocal;
typedef struct FbPins FbPins;
typedef FbRef (*FbEntry)(void);
typedef uint64_t (*FbCreate)(void);
typedef void (*FbDrop)(uint64_t, uint64_t);

typedef struct {
#ifndef Py_TARGET_ABI3T
    PyObject_HEAD
#endif
        uint64_t handle;
    uint64_t pool;
    /* -1 for a mutating call, otherwise the number of snapshot readers. */
    atomic_int borrows;
    FbDrop drop;
    /* An immutable tuple of (token index, *objects), or NULL. */
    PyObject *links;
    PyObject *weakrefs;
    PyObject *dict;
} FbInstance;

#ifdef Py_TARGET_ABI3T
extern char fb_instance_token;
#endif

typedef struct {
    PyObject *type;
    FbDrop drop;
    uint64_t pool;
    int parent;
} FbType;

#define FB_NAME_SLOTS 8
typedef struct {
    FbType *types;
    size_t count;
    PyObject *greenlet_name;
    PyObject *names[FB_NAME_SLOTS];
} FbState;

typedef struct {
    PyThreadState *thread;
    PyObject *getcurrent;
    uintptr_t stack;
} FbStack;

/* The caller holds the module, receiver and bound arguments until return.
 * A prefix of the local table borrows these objects. The frame owns every
 * later slot, including when a Blood trap returns directly to fb_finish. */
#define FB_INLINE_ROOTS 4
typedef struct FbFrame {
    struct FbFrame *parent;
    PyObject *module;
    FbState *state;
    PyObject *receiver;
    PyObject *requested_type;
    PyObject *const *args;
    size_t nargs;
    FbRef base;
    size_t used, capacity, nborrowed;
    FbLocal *objects;
    FbPins *pins;
    FbStack previous;
    PyThreadState *detached;
    bool converting_operand;
    FbInstance *guard;
    PyObject *guard_object;
    FbInstance *snapshot;
    PyObject *snapshot_object;
    size_t nroots;
    PyObject *borrowed_links;
    PyObject *pending_links;
    FbLocal small[16];
    PyObject *roots[FB_INLINE_ROOTS];
} FbFrame;

extern _Thread_local FbFrame *fb_frame;
int fb_begin(FbFrame *frame, PyObject *module, FbState *state);
PyObject *fb_finish(FbFrame *frame, FbRef result);
void fb_trap(void);
FbRef fb_keep(PyObject *owned);
PyObject *fb_lookup(FbRef ref);
PyObject *fb_attribute_name(const uint8_t *s, size_t len);
PyObject *fb_lookup_root(FbFrame *frame, FbRef ref);
Py_buffer *fb_view(FbRef ref, bool writable);
FbRef fb_arg(uint64_t i);
bool fb_provided(uint64_t i);
FbRef fb_buffer(FbRef ref, bool writable);
int fb_request(FbSpan *span, FbRef obj, bool write, const char *where);
const char *fb_span_dtype(const FbSpan *span);
FbRef fb_no_overload(const FbSpan *span, const char *expected);
int fb_require_shape(const FbSpan *span, size_t rank, const int64_t *dims, const char *expected);
bool fb_needs_output(size_t arg);
FbRef fb_output(FbSpan *span, size_t arg, FbSpan *like, const char *dtype, const char *where);
int fb_lend(FbSpan *spans, size_t index, const char *dtype, size_t alignment, bool nd, bool strided,
            FbLayout *layout);
int fb_number(size_t arg, const char *dtype, FbNumber *out);
int fb_check_f32(double value);
void fb_return_loans(void);
void fb_detach(void);
void fb_attach(void);
#endif

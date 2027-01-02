#include "frame.h"

/* Match one primitive PEP 3118 item, including platform-sized long and
 * size_t. Never reinterpret structured, pointer or object buffers. */
static const char *item_type(const Py_buffer *v, bool *swap) {
    const char *fmt = v->format ? v->format : "B";
    const uint16_t one = 1;
    const bool little = *(const uint8_t *)&one == 1;
    *swap = false;
    if (*fmt && strchr("@=<>!", *fmt)) {
        if (*fmt == '<') *swap = !little;
        if (*fmt == '>' || *fmt == '!') *swap = little;
        fmt++;
    }
    if (*fmt == '1') fmt++;
    if (*fmt == 'Z') {
        if (!fmt[1] || fmt[2]) return NULL;
        if (fmt[1] == 'd' && v->itemsize == 16) return "c16";
        if (fmt[1] == 'f' && v->itemsize == 8) return "c8";
        return NULL;
    }
    if (!*fmt || fmt[1]) return NULL;
    switch (*fmt) {
    case '?':
        return v->itemsize == 1 ? "b1" : NULL;
    case 'b':
        return v->itemsize == 1 ? "i1" : NULL;
    case 'B':
        return v->itemsize == 1 ? "u1" : NULL;
    case 'h':
        return v->itemsize == 2 ? "i2" : NULL;
    case 'H':
        return v->itemsize == 2 ? "u2" : NULL;
    case 'i':
        return v->itemsize == 4 ? "i4" : NULL;
    case 'I':
        return v->itemsize == 4 ? "u4" : NULL;
    case 'l':
    case 'n':
        return v->itemsize == 4 ? "i4" : v->itemsize == 8 ? "i8" : NULL;
    case 'L':
    case 'N':
        return v->itemsize == 4 ? "u4" : v->itemsize == 8 ? "u8" : NULL;
    case 'q':
        return v->itemsize == 8 ? "i8" : NULL;
    case 'Q':
        return v->itemsize == 8 ? "u8" : NULL;
    case 'f':
        return v->itemsize == 4 ? "f4" : NULL;
    case 'e':
        return v->itemsize == 2 ? "f2" : NULL;
    case 'd':
        return v->itemsize == 8 ? "f8" : NULL;
    }
    return NULL;
}

static const char *dtype_name(const char *code) {
    const char *codes[] = {"i1", "i2", "i4", "i8", "u1", "u2",  "u4",
                           "u8", "f2", "f4", "f8", "c8", "c16", "b1"};
    const char *names[] = {"int8",    "int16",     "int32",      "int64",   "uint8",
                           "uint16",  "uint32",    "uint64",     "float16", "float32",
                           "float64", "complex64", "complex128", "bool"};
    for (size_t i = 0; i < sizeof(codes) / sizeof(*codes); ++i)
        if (!strcmp(code, codes[i])) return names[i];
    return code;
}

static int64_t check_layout(const Py_buffer *v, const char *dtype, bool *swap, const char *where) {
    const char *actual = item_type(v, swap);
    if (!actual || strcmp(actual, dtype) != 0) {
        PyErr_Format(PyExc_TypeError,
                     "%s expected array dtype %s, got %s (buffer format '%s', %zd bytes)", where,
                     dtype_name(dtype), actual ? dtype_name(actual) : "an unsupported dtype",
                     v->format ? v->format : "B", v->itemsize);
        return -1;
    }
    if (v->ndim && !v->strides) {
        PyErr_SetString(PyExc_BufferError, "missing array strides");
        return -1;
    }
    Py_ssize_t count = 1;
    for (int i = 0; i < v->ndim; i++) {
        if (!v->shape[i]) {
            count = 0;
            break;
        }
    }
    for (int i = 0; count && i < v->ndim; i++) {
        if (v->shape[i] > PY_SSIZE_T_MAX / count) {
            PyErr_SetString(PyExc_OverflowError, "array shape is too large");
            return -1;
        }
        count *= v->shape[i];
    }
    if (v->len % v->itemsize || v->len / v->itemsize != count) {
        PyErr_SetString(PyExc_BufferError, "array shape does not match buffer length");
        return -1;
    }
    return count;
}

int64_t fb_array_size(FbRef ref, const uint8_t *dtype, size_t len) {
    Py_buffer *v = fb_view(ref, false);
    if (!v) return -1;
    if (len != 2 && len != 3) {
        PyErr_SetString(PyExc_TypeError, "unsupported array element type");
        return -1;
    }
    char expected[4] = {0};
    memcpy(expected, dtype, len);
    bool swap;
    return check_layout(v, expected, &swap, "argument");
}

static int coordinates(const Py_buffer *v, const int64_t *input, size_t rank, Py_ssize_t *out) {
    if (rank != (size_t)v->ndim) {
        PyErr_SetString(PyExc_IndexError, "expected one index per array dimension");
        return -1;
    }
    for (size_t i = 0; i < rank; i++) {
        int64_t pos = input[i];
        if (pos < 0) pos += v->shape[i];
        if (pos < 0 || pos >= v->shape[i]) {
            PyErr_SetString(PyExc_IndexError, "array index out of range");
            return -1;
        }
        out[i] = (Py_ssize_t)pos;
    }
    return 0;
}

static PyObject *dimensions(const Py_ssize_t *items, int rank) {
    PyObject *values = PyTuple_New(rank);
    if (!values) return NULL;
    for (int i = 0; i < rank; ++i) {
        PyObject *v = PyLong_FromSsize_t(items[i]);
        if (!v || PyTuple_SetItem(values, i, v) < 0) {
            Py_DECREF(values);
            return NULL;
        }
    }
    return values;
}

/* Each successful export is owned by the frame, including on error, trap
 * and re-entry. Finish Python callbacks before computing the final spans. */
int fb_request(FbSpan *span, FbRef obj, bool write, const char *where) {
    PyObject *value = obj ? fb_lookup(obj) : NULL;
    if (!value) return -1;
    if (!PyObject_CheckBuffer(value)) {
        PyErr_Format(PyExc_TypeError, "%s expects a buffer, got %R", where,
                     (PyObject *)Py_TYPE(value));
        return -1;
    }
    FbRef ref = fb_buffer(obj, write);
    span->view = ref ? fb_view(ref, write) : NULL;
    span->writable = write;
    span->where = where;
    return span->view ? 0 : -1;
}

/* Dispatch reuses the live export. fb_lend still validates byte order,
 * alignment, aliasing and strides after all Python callbacks have run. */
const char *fb_span_dtype(const FbSpan *span) {
    bool swap;
    const char *code = item_type(span->view, &swap);
    return code ? code : "";
}

FbRef fb_no_overload(const FbSpan *span, const char *expected) {
    Py_buffer *v = span->view;
    const char *code = fb_span_dtype(span);
    PyObject *shape = dimensions(v->shape, v->ndim);
    if (!shape) return 0;
    PyObject *strides = v->strides ? dimensions(v->strides, v->ndim) : Py_NewRef(Py_None);
    if (strides) {
        PyErr_Format(PyExc_TypeError,
                     "%s expected dtype %s, got %s (format '%s', shape=%R, strides=%R)",
                     span->where, expected, *code ? dtype_name(code) : "an unsupported dtype",
                     v->format ? v->format : "B", shape, strides);
        Py_DECREF(strides);
    }
    Py_DECREF(shape);
    return 0;
}

int fb_require_shape(const FbSpan *span, size_t rank, const int64_t *dims, const char *expected) {
    Py_buffer *v = span->view;
    if ((size_t)v->ndim == rank) {
        size_t axis = 0;
        while (axis < rank && (dims[axis] < 0 || dims[axis] == v->shape[axis]))
            ++axis;
        if (axis == rank) return 0;
    }
    PyObject *actual = dimensions(v->shape, v->ndim);
    if (actual) {
        PyErr_Format(PyExc_ValueError, "%s expected shape %s, got %R", span->where, expected,
                     actual);
        Py_DECREF(actual);
    }
    return -1;
}

bool fb_needs_output(size_t arg) {
    return !fb_provided(arg) || fb_frame->args[arg] == Py_None;
}

/* Allocate only when out is omitted. Zero initialization also gives kernels
 * that write just part of the result deterministic, non-sensitive values. */
FbRef fb_output(FbSpan *span, size_t arg, FbSpan *like, const char *dtype, const char *where) {
    FbRef result;
    if (fb_needs_output(arg)) {
        PyObject *numpy = PyImport_ImportModule("numpy");
        if (!numpy) return 0;
        PyObject *shape = dimensions(like->view->shape, like->view->ndim);
        PyObject *zeros = shape ? PyObject_CallMethod(numpy, "zeros", "Os", shape, dtype) : NULL;
        Py_XDECREF(shape);
        Py_DECREF(numpy);
        if (!zeros) return 0;
        result = fb_keep(zeros);
    } else {
        result = fb_arg(arg);
    }
    if (!result || fb_request(span, result, true, where) < 0) return 0;
    Py_buffer *v = span->view, *source = like->view;
    if (v->ndim != source->ndim ||
        (v->ndim && memcmp(v->shape, source->shape, sizeof(Py_ssize_t) * v->ndim))) {
        PyObject *expected = dimensions(source->shape, source->ndim);
        PyObject *actual = expected ? dimensions(v->shape, v->ndim) : NULL;
        if (actual)
            PyErr_Format(PyExc_ValueError, "%s expected shape %R like %s, got %R", where, expected,
                         like->where, actual);
        Py_XDECREF(actual);
        Py_XDECREF(expected);
        return 0;
    }
    return result;
}

static int layout_error(FbSpan *span, const char *reason) {
    Py_buffer *v = span->view;
    PyObject *shape = dimensions(v->shape, v->ndim);
    PyObject *strides = shape ? dimensions(v->strides, v->ndim) : NULL;
    if (strides)
        PyErr_Format(PyExc_BufferError, "%s borrow requires %s (ndim=%d, shape=%R, strides=%R)",
                     span->where, reason, v->ndim, shape, strides);
    Py_XDECREF(strides);
    Py_XDECREF(shape);
    return -1;
}

/* Only py.View<T> can see a non-contiguous export. Its private data span
 * starts at the lowest address, with a separate logical origin. No raw mut
 * slice may include holes or self-overlap, even for a single argument. */
int fb_lend(FbSpan *spans, size_t index, const char *dtype, size_t alignment, bool nd, bool strided,
            FbLayout *layout) {
    FbSpan *span = &spans[index];
    Py_buffer *v = span->view;
    bool swap;
    int64_t count = check_layout(v, dtype, &swap, span->where);
    if (count < 0) return -1;
    if (!nd && v->ndim != 1) return layout_error(span, "a one-dimensional buffer");
    if (v->suboffsets) return layout_error(span, "direct storage without suboffsets");
    if (v->itemsize != 1 && swap) return layout_error(span, "native byte order");
    if (count && (uintptr_t)v->buf % alignment) return layout_error(span, "aligned storage");
    if ((!strided || span->writable) && !PyBuffer_IsContiguous(v, 'C'))
        return layout_error(span, "C-contiguous storage");
    size_t before = 0, size = (size_t)v->len;
    if (layout) {
        layout->rank = (size_t)v->ndim;
        layout->itemsize = (uint64_t)v->itemsize;
        if (strided && count) size = (size_t)v->itemsize;
        for (int i = 0; i < v->ndim; ++i) {
            Py_ssize_t dim = v->shape[i], stride = v->strides[i];
            layout->shape[i] = (uint64_t)dim;
            layout->strides[i] = stride;
            if (!strided || !count || dim <= 1) continue;
            if (stride % v->itemsize) return layout_error(span, "whole-element strides");
            size_t step = stride < 0 ? (size_t)0 - (size_t)stride : (size_t)stride;
            if (step > ((size_t)PY_SSIZE_T_MAX - size) / (size_t)(dim - 1))
                return layout_error(span, "a representable address range");
            size_t delta = (size_t)(dim - 1) * step;
            size += delta;
            if (stride < 0) before += delta;
        }
        layout->origin = before / (size_t)v->itemsize;
    }
    uintptr_t a = (uintptr_t)v->buf;
    if (a < before || UINTPTR_MAX - (a - before) < size)
        return layout_error(span, "a representable address range");
    a -= before;
    for (size_t i = 0; size && i < index; i++) {
        if (!spans[i].bytes || !(span->writable || spans[i].writable)) continue;
        uintptr_t b = (uintptr_t)spans[i].data;
        if (a <= b ? b - a < size : a - b < spans[i].bytes) {
            PyErr_Format(PyExc_BufferError,
                         "%s and %s have overlapping buffers with a writable argument",
                         spans[i].where, span->where);
            return -1;
        }
    }
    span->data = (void *)a;
    span->count = strided ? size / (size_t)v->itemsize : (size_t)count;
    span->bytes = size;
    return 0;
}

/* Copy in one pass, including unaligned data. For complex values each
 * component has its own byte order. No temporary array is needed. */
static void swap_copy(uint8_t *dest, const uint8_t *src, size_t n, size_t component) {
#define SWAP_PARTS(bits)                                                                           \
    for (size_t i = 0; i < n; i += sizeof(uint##bits##_t)) {                                       \
        uint##bits##_t part;                                                                       \
        memcpy(&part, src + i, sizeof(part));                                                      \
        part = __builtin_bswap##bits(part);                                                        \
        memcpy(dest + i, &part, sizeof(part));                                                     \
    }
    switch (component) {
    case 2:
        SWAP_PARTS(16) break;
    case 4:
        SWAP_PARTS(32) break;
    case 8:
        SWAP_PARTS(64) break;
    }
#undef SWAP_PARTS
}

static void swap_strided(const Py_buffer *view, uint8_t *dest, const uint8_t *src, size_t n,
                         size_t component) {
    Py_ssize_t coords[PyBUF_MAX_NDIM] = {0};
    size_t width = (size_t)view->itemsize;
    for (size_t i = 0; i < n; i += width) {
        uint8_t *p = PyBuffer_GetPointer(view, coords);
        if (dest)
            swap_copy(dest + i, p, width, component);
        else
            swap_copy(p, src + i, width, component);
        for (int axis = view->ndim - 1; axis >= 0; axis--) {
            if (++coords[axis] < view->shape[axis]) break;
            coords[axis] = 0;
        }
    }
}

static int transfer(FbRef ref, bool one, const int64_t *indices, size_t rank, const char *dtype,
                    size_t width, size_t count, void *dest, const void *src, bool write) {
    Py_buffer *v = fb_view(ref, write);
    if (!v) return -1;
    bool swap;
    int64_t length = check_layout(v, dtype, &swap, "argument");
    if (length < 0) return -1;
    if (width != (size_t)v->itemsize || count != (one ? 1u : (size_t)length)) {
        PyErr_SetString(PyExc_ValueError, "array value count does not match the buffer");
        return -1;
    }
    Py_ssize_t coords[PyBUF_MAX_NDIM];
    if (one && coordinates(v, indices, rank, coords) < 0) return -1;
    if (!count) return 0;
    size_t n = count * width;
    size_t component = *dtype == 'c' ? width / 2 : width;
    PyObject *owner = fb_buffer_owner(v->obj);
    if (!owner) return -1;
    swap = swap && component > 1;
    int status = 0;
    FB_BEGIN_ACCESS(owner);
    if (one || PyBuffer_IsContiguous(v, 'C')) {
        void *ptr = one && rank ? PyBuffer_GetPointer(v, coords) : v->buf;
        void *to = write ? ptr : dest;
        const void *from = write ? src : ptr;
        if (swap)
            swap_copy(to, from, n, component);
        else
            memcpy(to, from, n);
    } else if (swap) {
        swap_strided(v, dest, src, n, component);
    } else if (write) {
        status = PyBuffer_FromContiguous(v, src, v->len, 'C');
    } else {
        status = PyBuffer_ToContiguous(dest, v, v->len, 'C');
    }
    FB_END_ACCESS();
    Py_DECREF(owner);
    if (!write && status == 0 && *dtype == 'b') {
        uint8_t *bits = dest;
        for (size_t i = 0; i < n; i++)
            bits[i] = bits[i] != 0;
    }
    return status;
}

#define FB_ARRAY(name, type, dtype)                                                                \
    int32_t fb_array_read_##name(FbRef ref, bool one, const int64_t *indices, size_t rank,         \
                                 type *out, size_t count) {                                        \
        return transfer(ref, one, indices, rank, dtype, sizeof(type), count, out, NULL, false);    \
    }                                                                                              \
    int32_t fb_array_write_##name(FbRef ref, bool one, const int64_t *indices, size_t rank,        \
                                  const type *data, size_t count) {                                \
        return transfer(ref, one, indices, rank, dtype, sizeof(type), count, NULL, data, true);    \
    }

FB_ARRAY(i8, int8_t, "i1")
FB_ARRAY(i16, int16_t, "i2")
FB_ARRAY(i32, int32_t, "i4")
FB_ARRAY(i64, int64_t, "i8")
FB_ARRAY(u8, uint8_t, "u1")
FB_ARRAY(u16, uint16_t, "u2")
FB_ARRAY(u32, uint32_t, "u4")
FB_ARRAY(u64, uint64_t, "u8")
FB_ARRAY(f32, float, "f4")
FB_ARRAY(f64, double, "f8")
FB_ARRAY(bool, bool, "b1")
FB_ARRAY(complex, FbComplex, "c16")

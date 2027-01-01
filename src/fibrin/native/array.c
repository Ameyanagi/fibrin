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
    if (strcmp(fmt, "Zd") == 0 && v->itemsize == 16) return "c16";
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
    case 'd':
        return v->itemsize == 8 ? "f8" : NULL;
    }
    return NULL;
}

static int64_t check_layout(const Py_buffer *v, const char *dtype, bool *swap) {
    const char *actual = item_type(v, swap);
    if (!actual || strcmp(actual, dtype) != 0) {
        PyErr_Format(PyExc_TypeError, "expected array dtype %s, got buffer format '%s' (%zd bytes)",
                     dtype, v->format ? v->format : "B", v->itemsize);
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
    return check_layout(v, expected, &swap);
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

/* Each capsule stays in the call frame through fb_finish, including on
 * traps. Validate every loan before the C adapter enters the Blood export. */
int fb_lend(FbSpan *spans, size_t index, size_t arg, const char *dtype, size_t alignment,
            bool write) {
    FbRef obj = fb_arg(arg);
    FbRef ref = obj ? fb_buffer(obj, write) : 0;
    Py_buffer *v = ref ? fb_view(ref, write) : NULL;
    if (!v) return -1;
    bool swap;
    int64_t count = check_layout(v, dtype, &swap);
    if (count < 0) return -1;
    if (v->ndim != 1 || !PyBuffer_IsContiguous(v, 'C') || v->suboffsets ||
        (v->itemsize != 1 && swap) || (count && (uintptr_t)v->buf % alignment)) {
        PyErr_SetString(
            PyExc_BufferError,
            "borrow requires a one-dimensional, contiguous, aligned buffer in native byte order");
        return -1;
    }
    for (size_t i = 0; count && i < index; i++) {
        if (!spans[i].count || !(write || spans[i].writable)) continue;
        uintptr_t a = (uintptr_t)v->buf, b = (uintptr_t)spans[i].data;
        if (a <= b ? b - a < (size_t)v->len : a - b < spans[i].bytes) {
            PyErr_SetString(PyExc_BufferError, "overlapping buffers with a writable argument");
            return -1;
        }
    }
    spans[index] = (FbSpan){v->buf, (size_t)count, (size_t)v->len, write};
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
    int64_t length = check_layout(v, dtype, &swap);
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

# Numeric arrays and scientific Python

Choose the interface by who owns the data.

| Use case | Blood type | Behavior |
| --- | --- | --- |
| Read an array, keep the values or work without the GIL | `py.Array<T>` | Own a C-order snapshot of the input and its shape |
| Run a numeric loop directly on contiguous storage | `@py(borrow)` and `[T]` or `mut [T]` | Lend the original one-dimensional storage to a synchronous function |
| Process a contiguous tensor in place | `@py(borrow, nd)` or a slice followed by `py.Layout` | Borrow any rank and optionally read its dimensions and strides |
| Read a reversed or transposed array | `py.View<T>` | Index a strided, read-only view without copying elements |
| Allocate or reuse an output | `@py(borrow, out="dest", like="x")` | Return the supplied output or a NumPy array with the shape of `x` |
| Inspect a layout or update a particular element in place | `py.Buffer` | Keep the export alive for the call. Use `get_at` or `set_at` with one signed index per axis |
| Accept lists or third-party array protocols, allowing conversion | `py.Object` | Call `o.coerce_array<T>()?` to ask NumPy for the requested dtype |

Input conversion needs only a PEP 3118 buffer. It works with `array.array`, `memoryview` and NumPy without NumPy headers or a NumPy build-time dependency. Returning an array or calling `coerce_array` needs NumPy at runtime. Declare `dependencies = ["numpy>=1.26"]` in your project's `[project]` table when you use those APIs.

## One name for multiple dtypes

Use `overload` on **every** implementation to dispatch a borrowed module
function by the first buffer's exact element type. This example accepts
stereo float32 and float64 buffers.

```rust
/// @py(name="gain", overload, borrow, shape="*,2", nogil)
pub fn gain32(mut x: [f32], by: f32) {
    for i in 0..x.len { x[i] *= by }
}

/// @py(name="gain", overload, borrow, shape="*,2", nogil)
pub fn gain64(mut x: [f64], by: f64) {
    for i in 0..x.len { x[i] *= by }
}
```

```python
import numpy as np
from stereo import gain

block = np.ones((480, 2), dtype=np.float32)
gain(block, 0.5)
assert block[0, 1] == 0.5
```

Fibrin binds the Python arguments once, converts scalar inputs and uses
the same buffer export for selection and the call. Each implementation
needs a distinct first buffer dtype. Names, parameter kinds, defaults,
shape, access modes, layouts and output policy must agree. Scalar types
must match or vary between `f32` and `f64`. Any additional buffers must
match the selected implementation, including caller-supplied `out=`.
Fibrin never converts an incompatible buffer to make an overload match.
It checks native byte order, alignment, writable access and overlap.

Use `shape="*,2"` for a variable number of rows with two columns, or
`rank=2` for any matrix. A shape has 1–64 comma-separated dimensions.
Each dimension is `*` or a nonnegative integer. These options also work
on a single borrowed kernel. They constrain the first borrowed argument
and imply multidimensional access for that argument. A mismatched shape
raises `ValueError` before the kernel runs.

The generated overloads name the precise NumPy dtypes, including the
return dtype for allocated output. Other compatible PEP 3118 exporters
work at runtime. The overload stubs focus on NumPy because the generic
Python buffer protocol has no dtype parameter. Type checking still cannot
prove contiguity, shape, aliasing or writability.

Run `fibrin verify examples/stereo --binding gain` to exercise **both**
specializations, shape failures and NumPy references in the
[stereo example](../examples/stereo/README.md). To keep generated inputs
bounded, fixed dimensions above a product of 4,096 require explicit tests.

## Owned values

```rust
/// @py(nogil)
pub fn total(a: py.Array<f64>) -> f64 {
    let result = 0.0f64
    for x in a.values { result += x }
    result
}

/// @py(nogil)
pub fn scaled(move a: py.Array<f64>, by: f64) -> py.Array<f64> {
    for i in 0..a.len() { a.values[i] *= by }
    a
}
```

```python
from array import array
import numpy as np

assert total(array("d", [1, 2, 3])) == 6
a = np.arange(12, dtype=">f8").reshape(3, 4)[:, ::-1]
np.testing.assert_array_equal(scaled(a, 2), a * 2)
```

The element type must match the buffer's format and width. Wrong dtypes raise `TypeError`. Fibrin handles byte order, unaligned data, transposes, reversed axes, broadcast strides and zero-length dimensions. A scalar has `shape == []` and one value. NumPy results have native byte order, C layout and independent storage.

| Blood element | NumPy dtype |
| --- | --- |
| `i8`, `i16`, `i32`, `i64` | `int8`, `int16`, `int32`, `int64` |
| `u8`, `u16`, `u32`, `u64` | `uint8`, `uint16`, `uint32`, `uint64` |
| `f32`, `f64` | `float32`, `float64` |
| `bool` | `bool` |
| `py.Complex` | `complex128` |

`a.len()` counts elements and `a.ndim()` counts axes. Use `a.values` for a flat loop, `a.get([row, col])?` and `a.set([row, col], value)?` for checked indexing. Negative indices count from the end of each axis. Use `py.Array.new(move shape, move values)?` to construct a result. Fibrin also validates the product of the dimensions before it allocates the Python result.

## Zero-copy numeric loops

Add `@py(borrow)` to a module function or static method when you want to operate on a contiguous vector in place. Without this directive, ordinary `[T]` parameters accept iterables and Fibrin owns a copy. A borrowed slice has no Python service and can also use `nogil`.

```rust
/// @py(borrow, nogil)
pub fn scale_in_place(mut a: [f64], by: f64 = 2.0) {
    for i in 0..a.len { a[i] *= by }
}

/// @py(borrow, nogil)
pub fn dot(a: [f64], b: [f64]) -> f64 fails { py.Error } {
    if a.len != b.len { fail py.value_error("different vector lengths") }
    let result = 0.0f64
    for i in 0..a.len { result += a[i] * b[i] }
    result
}
```

```python
from array import array

data = array("d", [1, 2, 3])
scale_in_place(data)
assert data.tolist() == [2, 4, 6]
assert dot(data, data) == 56
```

By default each slice needs an aligned, C-contiguous, one-dimensional buffer with matching native byte order. Fixed-width integers, `f32`, `f64` and `py.Complex` (`complex128`) are supported. Use `py.Array<bool>` for booleans so Fibrin can normalize nonzero bytes to true. The remaining arguments and the result can be numeric scalars or booleans. A unit return, declared errors and `Result` work too. Functions must be synchronous and require no services. Conversion and Python exception handling take place outside the borrow.

**Keep the storage stable for the whole call.** Readers may share a buffer. A `mut` slice requires exclusive access. Fibrin rejects overlapping arguments when either is writable. It cannot prevent access through another thread, a separate view or a native library. Synchronize those accesses, including on free-threaded Python. Writes are immediate and a failure does not roll them back. Use `py.Array<T>` when you need an independent copy.

## Multidimensional arrays without copies

Run the following examples from a Fibrin checkout with NumPy installed. Use `fibrin develop examples/arrays` to install the [vector_math module](../examples/arrays/src/vectors.blood) into your virtual environment.

Choose `@py(borrow, nd)` for a contiguous array of any rank. Blood receives a flat slice over the original data. Put `py.Layout` immediately after a slice to read its dimensions and signed byte strides. Fibrin supplies the layout automatically and leaves it out of the Python signature. Only this small piece of metadata is copied.

```rust
/// @py(borrow, nogil)
pub fn add_at(mut x: [f64], layout: py.Layout, row: i64, col: i64, value: f64) fails { py.Error } {
    x[layout.index([row, col])?] += value
}

/// @py(borrow, nogil)
pub fn read_matrix(x: py.View<f64>, i: i64, j: i64) -> f64 fails { py.Error } {
    x.get([i, j])?
}
```

```python
import numpy as np
from vector_math import add_at, amplify_into, read_matrix

x = np.arange(12.0).reshape(3, 4)
add_at(x, 1, -1, 10.0)
assert x[1, -1] == 17.0
assert read_matrix(x.T[::-1], 0, 1) == 17.0
```

Use `py.View<T>` to read a transpose, a slice with gaps, a reversed axis, or broadcast data directly. Its methods include `ndim()`, `shape()`, `strides()` and checked `get(indices)?`. Negative indices count from the end. Strides for nontrivial axes must be multiples of the element size. All borrows require native byte order and alignment. Writable slices are always C-contiguous. Overlap checks cover the entire physical address range, including gaps. Two interleaved views may therefore be rejected if either is writable.

## Reuse an output buffer

Name a final mutable slice and the read-only input that supplies its shape. The kernel returns unit and may fail. The Python call returns the exact object passed as `out=`. Omitting `out` or passing `None` allocates a zero-filled NumPy array. Add NumPy as a runtime dependency for allocation. Providing your own output works with any compatible buffer.

```rust
/// @py(borrow, nd, nogil, out="dest", like="x")
pub fn amplify_into(x: [f64], by: f64, mut dest: [f64]) {
    for i in 0..x.len { dest[i] = x[i] * by }
}
```

```python
x = np.arange(12.0).reshape(3, 4)
y = amplify_into(x, 2.0)
assert amplify_into(x, 3.0, out=y) is y
np.testing.assert_array_equal(y, 3 * x)
```

A supplied output must have the exact shape, the declared element type and writable C-contiguous storage disjoint from the inputs. If the kernel raises, any writes it already made remain visible. Keep the original storage valid during buffer hooks and on other threads. Never resize an exported array with `refcheck=False`.

## Working with existing storage

```rust
pub fn replace_last(a: py.Buffer, value: f64) -> f64 needs { py.Python } fails { py.Error } {
    let old = a.get_at<f64>([-1])?
    a.set_at([-1], value)?
    old
}
```

These operations access the original data. `a.copy_from<f64>(values)?` writes exactly one value per logical element in C order. Repeated addresses in a strided destination receive writes in that order. Use `a.to_array<f64>()?` to copy a view, `o.as_array<f64>()?` to copy an object supporting the buffer protocol or `a.numpy()?` to convert an owned array to an object for a Python callback. See [export lifetime and writable access](types.md#buffer-access).

## Python libraries

```rust
pub fn as_doubles(data: py.Object) -> py.Array<f64> needs { py.Python } fails { py.Error } {
    data.coerce_array<f64>()?
}
```

This calls `numpy.asarray(data, "f8")` before taking the snapshot. A conversion can allocate memory, change precision or propagate a Python exception. For data with missing values or device storage, choose a representation explicitly on the Python side.

| Library | Example input |
| --- | --- |
| pandas | `total(frame.to_numpy(dtype="float64", copy=False))` or `as_doubles(frame["value"])` |
| Polars | `as_doubles(series)` |
| PyArrow | `total(column.to_numpy(zero_copy_only=True))` for a compatible non-null double column |
| SciPy | `total(csr_matrix.data)` sums the stored double values without densifying the matrix |
| xarray | `as_doubles(data_array)` converts the values, leaving named coordinates in Python |
| Pillow | `np.asarray(image)` for pixel data, usually `py.Array<u8>` |
| PyTorch | `tensor.detach().cpu().numpy()` for a compatible CPU view. Moving to CPU may copy |

The [array extension](../tests/fixtures/arrays/src/arrays.blood) and [package integration tests](../tests/test_science.py) exercise these paths, including callbacks into SciPy, scikit-learn and PyTorch. Run `python -m pip install -e '.[test,science]'` and `python -m pytest tests/test_arrays.py tests/test_science.py`. The PyTorch test runs when `torch` is installed in that environment.

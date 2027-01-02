# Performance and memory

## Choose an interface

Run [`fibrin inspect`](inspection.md) on your project to locate array copies,
output allocations, collection conversions and receiver snapshots before
timing the actual workload.

| Input or operation | Starting point | What it costs |
| --- | --- | --- |
| A Python iterable of numbers | `Vec<i64>` or another numeric vector | Fibrin reads up to 128 items at a time into owned storage. It can index built-in tuples and, on GIL-only builds, built-in lists directly. Numeric list results use a preallocated Python list. |
| A strided matrix or a computation that returns an array | `py.Array<f64>` | A C-order copy normalizes the strides and byte order. Returning a NumPy array creates independent storage. |
| A contiguous numeric vector with a scalar result or in-place update | `@py(borrow, nogil)` and `[f64]` or `mut [f64]` | A buffer export pins the original allocation during the call. Add `nd` for higher ranks. The caller must synchronize access. |
| Repeated transforms with a separate destination | `@py(borrow, nd, out="dest", like="x")` | Supply `out=` to reuse storage. Omit it to allocate an array with the input shape. |
| Reading a transposed or reversed view | `py.View<f64>` with `@py(borrow)` | Preserves signed strides. Indexed reads include bounds and offset checks. |
| An occasional change to a strided buffer | `py.Buffer` | Reads and writes individual elements without copying the whole array. |
| Repeated queries on a native class | An immutable receiver or parameter | Reads share the existing snapshot. A `mut` method clones the value before updating it. |
| A loop calling Python | `py.checkpoint()` and `release()` | Release temporary references each iteration. Pin only values that must survive the checkpoint. |

Use `move` for an owned vector or array that the function will consume. A plain immutable parameter can be read without cloning it. Releasing the GIL helps other threads run during substantial work. For short scalar calls, detaching and reattaching the thread can cost more than the computation. See [array requirements](arrays.md), [class snapshots](classes.md#snapshots-and-failures) and [reference lifetimes](objects.md).

## Run the benchmarks

From the repository root, install Fibrin in a virtual environment with the Blood toolchain and Python headers available.

```sh
python -m pip install -e '.[numpy]'
python benchmarks/run.py
python benchmarks/run.py --arrays --json
```

The [runner](../benchmarks/run.py) builds optimized wheels, unpacks them in a temporary directory and runs isolated Python processes. `--arrays` adds the [array kernels](../tests/fixtures/arrays/src/arrays.blood) and requires NumPy. Without it, the [core benchmark](../benchmarks/src/bench.blood) needs only the standard library and Fibrin.

The `fails_success`, `result_success` and `kernel_success` cases measure successful calls with a declared failure, a returned `Result` and a borrowed slice. Their `_raise` counterparts include constructing and catching an `InputError`. The benchmark enables [rich errors](errors.md#enable-rich-errors) with one signed integer detail. Build a second wheel with `rich-errors = false` in the benchmark project to measure the same calls with message-only exceptions.

### Measure dispatch and receiver snapshots

The `--arrays` run compares `direct_f4_*` and `dispatch_f4_*` on the same
contiguous float32 blocks. The `f8` cases use float64. Both paths call the
same Blood loops. The suffix counts elements, so 960 means 480 stereo
frames. `numpy_f4_*` measures NumPy's in-place multiply. `convert_f4_*`
includes conversion into a reusable float64 block, the double-precision
kernel and copying the result back. Compare these measurements before
choosing a kernel for a workload.

The `snapshot_*` cases read one value and advance a cursor in an object
that also owns a vector. `split_*` performs the same operation with a
small mutable cursor and a separate immutable `Series`. Increasing the
vector from 960 to 1,000,000 elements exposes the cost of cloning it on
every update. Keeping large read-only state separate avoids the clone
while retaining the [failure semantics](classes.md#snapshots-and-failures).
For real signal processing, also consider doing a whole block per call.

To compare two versions, build this same benchmark with each version and pass the corresponding wheel to the runner. The second command accepts an existing wheel even when the current checkout has changed.

```sh
fibrin build benchmarks -r --offline -o build/bench
python benchmarks/run.py --wheel build/bench/fibrin_bench-*.whl --json
```

Each timing is the median of seven samples with an adaptive iteration count. The timed expressions include Python dispatch, argument conversion, return conversion and destruction of the result. Setup, compilation and the creation of shared input objects are outside the timed region. Memory cases run in fresh processes. The runner subtracts the previous peak resident set size from the peak after one operation. This measures growth in resident memory, not the number of allocations. Small changes can be hidden by prior peaks or allocator reuse.

## Compare release wheels

Put one `fibrin_bench` wheel and one `fibrin_arrays` wheel in each directory. Build the two projects in each checkout using its own installed Fibrin version. Run the same [comparison driver](../benchmarks/compare.py) on both sets of wheels.

```sh
fibrin build benchmarks -r --offline -o build/head
fibrin build tests/fixtures/arrays -r --offline -o build/head
python benchmarks/compare.py --base build/base --head build/head --output build/results.json
```

Pull requests run both sets on the same Linux machine. Each of three rounds alternates which version runs first. CI uses the median of the paired time ratios. It flags more than 1.5× for bulk operations and 2× for small calls. These generous limits allow for shared-runner noise. Every build also checks peak growth, including a 4 MiB limit on borrowing and output reuse. Copying one million doubles would require about 7.6 MiB.

The dispatch table compares two calls in the candidate wheel even if the
baseline predates overloads. The final column is the median of each round's
dispatch time minus the time for the direct call. Small differences in either
direction can be measurement noise. The peak-memory tests allow 2 MiB for a
million float32 elements and 4 MiB for a million float64 elements. These
limits are smaller than a full copy. The cursor comparison measures one
read after constructing the receiver and filling its data.

## Stereo array measurements

These release wheels used Blood 0.0.30, CPython 3.14.4, Clang 21.1.8, NumPy 2.6.0 and the CPython 3.11 stable ABI on Linux x86-64, AMD Ryzen 9 7940HS. The numbers are medians from three runs of the same driver. The two-dimensional input has 500,000 frames of two `float64` channels.

| Operation | Time per call | Additional peak memory |
| --- | ---: | ---: |
| Scale a flat buffer in place | 97.4 µs | 0.1 MiB |
| Scale stereo in place | 97.4 µs | 0.1 MiB |
| Allocate a stereo result | 285 µs | 7.8 MiB |
| Reuse a separate stereo destination with `out=` | 231 µs | 0.1 MiB |

The flat in-place call took 97.5 µs on the earlier `e515347` wheel in the same run. The small difference is within normal measurement noise.

## Earlier reference measurements

Measured on Linux x86-64, AMD Ryzen 9 7940HS, CPython 3.14.4, Blood 0.0.28, Clang 21.1.8 and NumPy 2.6.0. Both builds used the CPython 3.11 stable ABI. Values are medians of three runs per build on the same host. These are workload-specific observations. Use the runner on your own data path before choosing a representation.

| Operation | Baseline `65b20e7` | Optimized `228dcfe` |
| --- | ---: | ---: |
| One integer, positional | 84.7 ns | 75.5 ns |
| One integer, keyword | 122 ns | 94.5 ns |
| Call a bound Python callback | 118.1 ns | 103.8 ns |
| Look up and call a Python method | 166.3 ns | 121 ns |
| Convert 20,000 Python integers and return the count | 448 µs | 88.0 µs |
| Convert, clone and return 20,000 integers | 859 µs | 270 µs |
| Index a class holding two million integers | 730 µs | 120.5 ns |
| Pass that instance as an immutable parameter and read its length | 719 µs | 108.3 ns |
| Read the last of one million stored Python handles | 39.5 ms | 128.5 ns |

For repeated attribute lookups, Fibrin reuses up to eight short names per module. Python resolves the attribute on every call, so replacing a method still takes effect immediately.

The large read improvements come from removing work proportional to the entire container. A read shares immutable storage and can look up the retained Python handle directly. Building a new instance or changing a large value still requires work proportional to its contents.

| Additional peak resident memory | Baseline | Optimized |
| --- | ---: | ---: |
| Count `range(2_000_000)` | 115.7 MiB | 15.2 MiB |
| Round-trip 450,000 dates | 226.5 MiB | 23.5 MiB |
| Count one million repeated Python objects | 15.6 MiB | 15.8 MiB |
| Count one million repeated `(int, object)` pairs | 191.4 MiB | 23.0 MiB |
| Store one million references and read the last one | 146.7 MiB | 38.7 MiB |

For one million contiguous `float64` elements, returning a scaled copy took 1.15 ms with 15.5 MiB peak growth. Scaling the original buffer in place took 99 µs with 0.1 MiB peak growth. The latter changes the input, so it is appropriate only when the caller can allow mutation.

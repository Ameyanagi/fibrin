# Performance and memory

## Choose an interface

| Input or operation | Starting point | What it costs |
| --- | --- | --- |
| A Python iterable of numbers | `Vec<i64>` or another numeric vector | Fibrin reads up to 128 items at a time into owned storage. Numeric list results use a preallocated Python list. |
| A strided matrix or a computation that returns an array | `py.Array<f64>` | A C-order copy normalizes the strides and byte order. Returning a NumPy array creates independent storage. |
| A contiguous numeric vector with a scalar result or in-place update | `@py(borrow, nogil)` and `[f64]` or `mut [f64]` | A buffer export pins the original allocation during the call. The caller must synchronize access. |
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

To compare two versions, build this same benchmark with each version and pass the corresponding wheel to the runner. The second command accepts an existing wheel even when the current checkout has changed.

```sh
fibrin build benchmarks -r --offline -o build/bench
python benchmarks/run.py --wheel build/bench/fibrin_bench-*.whl --json
```

Each timing is the median of seven samples with an adaptive iteration count. The timed expressions include Python dispatch, argument conversion, return conversion and destruction of the result. Setup, compilation and the creation of shared input objects are outside the timed region. Memory cases run in fresh processes. The runner subtracts the previous peak resident set size from the peak after one operation. This measures growth in resident memory, not the number of allocations. Small changes can be hidden by prior peaks or allocator reuse.

## Reference measurements

Measured on Linux x86-64, AMD Ryzen 9 7940HS, CPython 3.14.4, Blood 0.0.28, Clang 21.1.8 and NumPy 2.6.0. Both builds used the CPython 3.11 stable ABI. Values are medians of three runs per build on the same host. These are workload-specific observations. Use the runner on your own data path before choosing a representation.

| Operation | Baseline `65b20e7` | Optimized `bcb274e` |
| --- | ---: | ---: |
| One integer, positional | 83.8 ns | 74.7 ns |
| One integer, keyword | 120.8 ns | 92.1 ns |
| Call a bound Python callback | 116.8 ns | 95.6 ns |
| Look up and call a Python method | 165 ns | 132 ns |
| Convert 20,000 Python integers and return the count | 456 µs | 117 µs |
| Convert, clone and return 20,000 integers | 867 µs | 295 µs |
| Index a class holding two million integers | 750 µs | 115 ns |
| Pass that instance as an immutable parameter and read its length | 729 µs | 106 ns |
| Read the last of one million stored Python handles | 39.1 ms | 118 ns |

The large read improvements come from removing work proportional to the entire container. A read shares immutable storage and can look up the retained Python handle directly. Building a new instance or changing a large value still requires work proportional to its contents.

| Additional peak resident memory | Baseline | Optimized |
| --- | ---: | ---: |
| Count `range(2_000_000)` | 115.6 MiB | 15.2 MiB |
| Round-trip 450,000 dates | 226.5 MiB | 23.5 MiB |
| Count one million repeated Python objects | 15.6 MiB | 15.8 MiB |
| Count one million repeated `(int, object)` pairs | 191.6 MiB | 23.0 MiB |
| Store one million references and read the last one | 146.6 MiB | 38.7 MiB |

For one million contiguous `float64` elements, returning a scaled copy took 1.04 ms with 15.4 MiB peak growth. Scaling the original buffer in place took 98 µs with 0.1 MiB peak growth. The latter changes the input, so it is appropriate only when the caller can allow mutation.

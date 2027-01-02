# <img src="docs/assets/fibrin.svg" width="36" alt=""> Fibrin

Write a Python extension in [Blood](https://github.com/anomalyco/blood). Fibrin reads the compiler's public interface, generates bindings and type hints, and builds a native wheel. It can also embed Python in a standalone Blood program.

```rust
namespace hello

pub fn greet(name: str = "world") -> str { "Hello, $name!" }

pub struct Counter { value: i64 }

pub fn Counter.increment(mut counter: Counter, by: i64 = 1) -> i64 {
    counter.value += by
    counter.value
}
```

```python
from hello import Counter, greet

assert greet() == "Hello, world!"
assert Counter(40).increment(by=2) == 42
```

**Alpha.** Fibrin targets Blood 0.0.30 and CPython 3.11+. Blood is pre-alpha and its compiler interface can change. Fibrin implements a growing set of [PyO3](https://pyo3.rs/) and [maturin](https://www.maturin.rs/) workflows. See [current coverage](#current-coverage) before adopting it.

[Getting started](docs/index.md) · [Bindings](docs/bindings.md) · [Arrays](docs/arrays.md) · [Packaging](docs/packaging.md) · [Testing](docs/testing.md) · [API inspection](docs/inspection.md) · [Performance](docs/performance.md)

## Try it

Install [Blood](https://github.com/anomalyco/blood#get-started), Clang 16 or newer (Clang 18+ on Linux arm64, Apple Clang 17+ on macOS), Git and Python development headers. Use a virtual environment on Linux x86-64, Linux arm64 or Apple Silicon macOS 15+. For Windows x64, see the [experimental Windows instructions](docs/packaging.md#windows-x64).

```sh
blood toolchain install 0.0.30
python3 -m venv .venv
. .venv/bin/activate
python -m pip install 'git+https://github.com/Ameyanagi/fibrin.git'
fibrin doctor
fibrin new demo
cd demo
fibrin verify --bindings
fibrin develop
python -c 'import demo; print(demo.add(19, 23))'
fibrin build --release --sdist
```

`verify --bindings` calls the same function directly in Blood and through the built Python wheel. It compares results, exceptions and changes to writable buffers. If they differ, it tries smaller inputs and prints a replay command. See [which functions it can check](docs/testing.md#compare-blood-and-python).

The last command writes a native wheel and a source archive under `dist/`. The wheel contains the compiled module and a generated `.pyi` file. Users installing the wheel do not need Blood, Fibrin or Clang.

For the exact example above, clone this repository, install it with `python -m pip install .`, then run `fibrin develop examples/hello`. Browse [its source](examples/hello/src/hello.blood) and [Python tests](examples/hello/tests/test_hello.py).

## Port an existing Python function

Start with [`fibrin init --dry-run`](docs/packaging.md#add-blood-to-an-existing-python-project) to preview a companion extension beside an existing Python package. Keep your original Python function for comparison. For example, the [clock extension](examples/clock/README.md) converts a frame number to nanoseconds.

```python
def frame_to_ns(frame, fps=60):
    return frame * 1_000_000_000 // fps
```

Point Fibrin at this implementation in your extension's `pyproject.toml`.

```toml
[tool.fibrin.verify.frame_to_ns]
reference = "tests/reference.py:frame_to_ns"
bounds = { frame = [0, 119], fps = [1, 240] }
```

From a Fibrin checkout, try the complete example.

```sh
fibrin inspect examples/clock
fibrin verify examples/clock --binding frame_to_ns --seed 42
fibrin verify examples/clock --replay tests/fibrin/rounding.json
```

If the Blood implementation rounds to the nearest nanosecond, both native calls agree but the [Python reference](docs/testing.md#compare-a-port-with-the-original-python-function) catches the error at frame 1. Save a minimized failure with `--save-failure tests/fibrin/case.json` and commit the case to keep checking it. For a stateful API, try [`fibrin verify examples/hello --binding Counter`](docs/testing.md#check-a-sequence-of-class-methods).

## Bindings

Use ordinary public functions in the configured namespace. Keep helpers private or attach `/// @py(skip)`. The optional directives are documentation comments understood by Fibrin. Blood still checks the original declarations.

The [binding reference](docs/bindings.md) covers directives, signatures, module initialization and explicit exports. See the [type conversion table](docs/types.md) for collections, paths, UUIDs, dates and times, complex numbers, arbitrary-precision integers, slices, and Python objects.

```rust
/// Raise an ordinary Python exception on invalid input.
pub fn positive(value: i64) -> i64 fails { py.Error } {
    if value < 1 { fail py.value_error("expected a positive integer") }
    value
}

/// Explicit Python signature and GIL release for a pure calculation.
/// @py(nogil, signature="(left, /, right=1)")
pub fn add(a: i64, b: i64) -> i64 { a + b }

/// Call a Python function and propagate its original exception.
pub fn apply(callback: py.Object, n: i64) -> py.Object needs { py.Python } fails { py.Error } {
    callback.call([py.int(n)?])?
}
```

The generated wrapper converts arguments first, calls the Blood function, then converts its result. It releases temporary Python references on return, failure or trap. Store a `py.Object` in an exported struct to keep the Python object alive across calls. Fibrin tracks these references through private fields, nested structs and supported containers. Untracked handles from a past call raise `ReferenceError`. See [Calling Python from Blood](docs/objects.md) for callbacks, scoped references and processing long streams.

A struct with public fields gets a constructor and properties. Define `Type.new` to customize construction. An instance method borrows the first parameter of its own type. Use `mut` to update it. Read methods can run concurrently. See the [binding fixtures](tests/fixtures/core/src/core.blood) for complete examples.

Use `Result<T, E>` or `fails { E }` to raise an exception. Mark a Blood error type with `/// @py(exception="ValueError")` to expose a custom Python exception derived from `ValueError`. Set `rich-errors = true` under `[tool.fibrin]` to give callers typed fields like `error.code`, nested exceptions like `LookupIssue.Expired` and standard Python errors like `FileNotFoundError`. The [error guide](docs/errors.md) shows how to use these features and preserve callback tracebacks.

### Records and enums

Use `@py(record)` for a struct with an automatic constructor when you want field-based equality, a readable `repr`, pickling, and `__replace__`. Add `frozen` for read-only fields and a hash based on the values. Add `order` for ordering or `kw_only` for a keyword-only constructor. [See examples and details](docs/classes.md).

```rust
pub enum Message {
    Ping
    Text(str)
    Move { x: i64, y: i64 }
}
```

```python
point = Message.Move(3, y=5)
assert isinstance(point, Message)
match point:
    case Message.Move(x, y):
        print(x + y)
```

Each variant of an enum with data is a frozen native class. A fieldless enum becomes a Python `Enum` or, with `@py(int_enum)`, an `IntEnum`.

### Holding a Python callback

```rust
pub struct Event { priv callback: py.Object }

pub fn Event.new(callback: py.Object) -> Event { Event { callback } }

pub fn Event.__call__(e: Event, value: py.Object) -> py.Object needs { py.Python } fails { py.Error } {
    e.callback.call([value])?
}
```

In Python, `event = Event(lambda x: x + 1)` keeps the function alive and `event(41)` returns `42`. When the callback refers back to the event, Python's cyclic garbage collector can reclaim both. Native classes support weak references. Add `/// @py(dict)` to the struct to allow extra Python attributes, or `/// @py(subclass)` to allow Python subclasses. The default record constructor supplies `__match_args__` for positional pattern matching.

### Operators and iteration

Declare Python's special methods on the Blood type. Fibrin fills the CPython slots that run when you use an operator, index an object or iterate over it.

```rust
pub struct Countdown { current: i64 }

pub fn Countdown.__next__(mut c: Countdown) -> Option<i64> {
    if c.current <= 0 { return .None }
    c.current -= 1
    .Some(c.current + 1)
}
```

In Python, `list(Countdown(3))` gives `[3, 2, 1]`. With a `__next__` method, the default `__iter__` returns the same object. An in-place operator such as `__iadd__` can mutate its receiver and return `()` to keep the same Python object. See the [protocol examples](tests/fixtures/core/src/protocols.blood) for arithmetic, comparisons, indexing, assignment, iteration and context managers.

Methods work with a snapshot of the Blood value. A `mut` method commits its changes on return or a declared failure. A checked runtime trap such as division by zero leaves the last committed value intact. Python callbacks and changes to other objects take effect immediately. Use [declared errors](docs/classes.md#snapshots-and-failures) for invalid input. Blood 0.0.30 can abandon live allocations on a native trap.

### Threads and interpreters

Use `/// @py(nogil)` on a computation that needs no Python service. Fibrin converts inputs before detaching from CPython and reattaches before converting results. Use `/// @py(asyncio, nogil)` to return an awaitable that runs the computation on an asyncio worker thread.

On free-threaded CPython 3.13+, the default wheel targets the selected interpreter and imports with the GIL disabled. For example, run `fibrin build --release -i 3.14t` with `python3.14t` on `PATH`. Set `gil-used = true` under `[tool.fibrin]` if your native dependencies require the GIL.

To ship one wheel for both standard and free-threaded CPython 3.15+, run `fibrin build --release -i 3.15 --abi3t`. This targets both [stable ABIs](https://docs.python.org/3/c-api/stable.html) with a single `.abi3t.so` extension. Use `abi3 = "3.15t"` in `[tool.fibrin]` for the same result with pip or another build frontend.

Threads can share instances. During a `mut` call, another read or update of that receiver raises `RuntimeError`. Readers that already have a snapshot can finish on the old value. Use a Python lock around updates that must wait for one another. Access to shared mutable buffers also needs synchronization with other writers, especially native libraries.

Standard CPython builds target the 3.11 stable ABI by default. Set `abi3 = "3.12"` or a higher minimum under `[tool.fibrin]` to enable the per-interpreter GIL slot. Use `--no-abi3` to compile against the exact interpreter instead. Classes, exceptions and retained objects are local to a module instance. The test suite checks isolated interpreters using Python 3.14's public API. On CPython 3.12.16 we observed crashes during simultaneous creation and destruction of interpreters, including a control that imported only `math`. Create and close interpreters sequentially on that version.

Use a [Blood package or workspace](docs/packaging.md#use-an-existing-blood-package) for dependencies, C sources and host services such as `std.sys.Fs`. Fibrin uses your package's grants and preserves relative workspace dependencies in the source distribution.

## Numeric arrays

The [stereo example](examples/stereo/README.md) exposes two kernels as one Python function. `gain(block, 0.5)` selects the exact `float32` or `float64` implementation and checks the two-channel shape before writing. See [dtype overloads and shapes](docs/arrays.md#one-name-for-multiple-dtypes).

Use `py.Array<T>` for a shape-preserving copy of a typed buffer. This function accepts a `float64` buffer, including a strided NumPy array, and returns a new NumPy array.

```rust
/// @py(nogil)
pub fn scaled(move a: py.Array<f64>, by: f64) -> py.Array<f64> {
    for i in 0..a.len() { a.values[i] *= by }
    a
}
```

Use `@py(borrow, nogil)` with a numeric slice for [zero-copy loops](docs/arrays.md#zero-copy-numeric-loops) on contiguous vectors. Add `nd` to accept any rank, use `py.Layout` for shape and strides, or take a read-only `py.View<T>` for strided data. The [matrix example](examples/arrays/README.md#use-a-numpy-matrix) shows how to reuse an output buffer.

```python
import numpy as np
from vector_math import amplify_into, read_matrix

x = np.arange(12.0).reshape(3, 4)
assert read_matrix(x.T[::-1], 0, 1) == 7
y = amplify_into(x, 2)
assert amplify_into(x, 3, out=y) is y
```

Use `py.Buffer` to change individual elements of a strided array. Input conversion uses Python's buffer protocol. Only returning a NumPy array or requesting NumPy coercion imports NumPy. See [numeric arrays and scientific Python](docs/arrays.md).

The [Fibrin examples](https://github.com/Ameyanagi/fibrin-examples) cover NumPy audio, structured exceptions and a wrapper around Bloodshot’s renderer.

The [performance guide](docs/performance.md) compares conversion costs, class reads and peak memory. Run `python benchmarks/run.py --arrays` to measure release wheels on your machine.

## Embed Python

```sh
fibrin run examples/embed.blood -- Ada
fibrin embed examples/embed.blood -o greet
./greet Ada
```

The [program](examples/embed.blood) imports Python modules and calls functions from Blood. Run a multi-file project with `fibrin run examples/hello -- Ada` or compile it with `fibrin embed examples/hello -r`. Use `-i /path/to/venv/bin/python` to choose the interpreter. The selected installation supplies the standard library and extension modules at runtime. See [embedding Python](docs/embedding.md) for entry functions, exit codes, import paths and static linking.

## Commands

| Command | Purpose |
| --- | --- |
| `fibrin new NAME [--mixed]` | Create a standalone module or a mixed Python and Blood package |
| `fibrin init [PATH] [--dry-run]` | Preview or create an extension alongside an existing Python package |
| `fibrin generate-ci [PATH]` | Generate a GitHub Actions workflow. Publishing is opt-in |
| `fibrin check` | Verify the generated Blood and stub syntax |
| `fibrin inspect [--json]` | Show the Python API, verification plan and potential copies |
| `fibrin api diff api.json` | Compare the current API with a saved snapshot |
| `fibrin stubgen` | Write Python type hints to disk |
| `fibrin test` | Run pytest or unittest against a freshly built wheel |
| `fibrin verify` | Check the bindings, run Blood tests and properties, then test the wheel |
| `fibrin verify --bindings` | Also compare generated Python calls with direct Blood calls |
| `fibrin verify --fail-on-new-skips api.json` | Fail if a binding loses automatic verification or a new one is skipped |
| `fibrin develop` | Install into a virtual environment. Add `--watch` to rebuild after edits |
| `fibrin clean` | Clear this project's development build cache |
| `fibrin build -r --sdist --validate` | Build an optimized wheel and source archive, then check the wheel on each selected interpreter |
| `fibrin sdist` | Create only the source distribution |
| `fibrin publish --dry-run` | Validate release artifacts locally without uploading |
| `fibrin run` and `fibrin embed` | Run or compile a program embedding Python |
| `fibrin doctor [PATH] --probe` | Check the selected toolchain and ABI, build offline and import the extension |

The PEP 517 and 660 backend is `fibrin.backend`. For a local checkout installed in the current environment, `pip install --no-build-isolation -e .` works inside a generated project. Generated projects pin the installed Fibrin version or Git revision and Blood toolchain.

For multi-interpreter builds, mixed projects, portable Linux wheels and Python build settings, see [Build and distribute an extension](docs/packaging.md).

## Current coverage

- Signed and unsigned integers through 64 bits, floats, strict booleans, Unicode, byte strings, buffer views, options, tuples, vectors, maps, sets, enums with or without payloads, structs, and dynamic Python objects.
- Positional-only and keyword-only arguments, defaults, `*args`, `**kwargs`, docstrings, constants, properties, class and static methods, subclassing, custom exceptions, callbacks, and asyncio thread offload.
- Standard CPython stable ABI from 3.11, version-specific builds, free-threaded CPython, and per-interpreter state.
- Native Linux and Apple Silicon builds, plus experimental Windows x64 extensions. Linux defaults to a local tag. Use `--compatibility manylinux` with auditwheel for a portability check and repair. PyPy, GraalPy, cross compilation, and full PyO3 protocol coverage remain open.

## Development

The [testing guide](docs/testing.md) covers `fibrin verify`, deterministic property tests, concurrency stress and sanitizers. The [vector math example](examples/arrays) includes a locked, test-only dependency on Blood's `verify` package.

```sh
python -m pip install -e '.[test]'
python -m pytest
ruff check src tests benchmarks tools
mypy src/fibrin
(cd src/fibrin/runtime && blood check && blood lint && blood test --engine native)
(cd src/fibrin/generator && blood check && blood lint)
```

Build the searchable documentation with `python -m pip install -e '.[docs]'` and `mkdocs build --strict`. The site is written to `build/docs/`. For live search and automatic rebuilds during editing, run `mkdocs serve`.

The [Blood runtime](src/fibrin/runtime/src) provides the object API. The [Blood generator](src/fibrin/generator/src) emits the typed adapters, CPython registration tables and stubs. The [C support code](src/fibrin/native) owns CPython references and call frames. The Python frontend reads Blood's compiler metadata and implements Python packaging.

## License

You may use Fibrin under either the [MIT License](LICENSE-MIT) or the [Apache License, Version 2.0](LICENSE-APACHE), at your option.

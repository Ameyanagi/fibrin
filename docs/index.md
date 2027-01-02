# Fibrin

Build a native Python module from ordinary Blood functions and structs. Fibrin reads the compiler's checked interface and produces a wheel, Python type hints and a source distribution. You can also [call Python from a Blood executable](embedding.md).

## Start a project

Fibrin is in alpha. Use Blood 0.0.30, CPython 3.11 or newer with its development headers, Clang 16 or newer (Clang 18+ on Linux arm64, Apple Clang 17+ on macOS) and Git. Supported native targets are Linux x86-64, Linux arm64 and Apple Silicon on macOS 15 or newer. [Windows x64 extensions](packaging.md#windows-x64) are experimental.

Install [Blood](https://github.com/anomalyco/blood#get-started), then create a Python virtual environment. If you're working from a local checkout of Fibrin, substitute `python -m pip install .` for the Git installation command.

```sh
blood toolchain install 0.0.30
python3 -m venv .venv
. .venv/bin/activate
python -m pip install 'git+https://github.com/Ameyanagi/fibrin.git'
fibrin doctor
fibrin new demo
cd demo
```

The new project contains `pyproject.toml`, `src/lib.blood` and tests in both languages. The sample `add` function is already public. Append this code to `src/lib.blood`.

```rust
/// Greet someone by name.
pub fn greet(name: str = "world") -> str { "Hello, $name!" }

pub struct Counter { value: i64 }

pub fn Counter.increment(mut c: Counter, by: i64 = 1) -> i64 {
    c.value += by
    c.value
}
```

## Test and import

```sh
fibrin verify --bindings
fibrin develop
```

`fibrin verify` checks the generated bindings, runs the Blood tests and tests a fresh wheel with Python. Add [`--bindings`](testing.md#compare-blood-and-python) to compare `add` and `greet` with direct Blood calls. Run [`fibrin verify --binding Counter`](testing.md#check-a-sequence-of-class-methods) to check how the counter changes over several calls. `fibrin develop` installs the module in the virtual environment. Use `fibrin develop --watch` to rebuild after edits and start a new Python process to pick up the changes.

```python
from demo import Counter, add, greet

assert add(19, 23) == 42
assert greet() == "Hello, world!"
counter = Counter(40)
assert counter.increment(by=2) == 42
assert counter.value == 42
```

A public struct gives you a constructor and properties. Its first parameter names the instance in Blood. `mut` allows the method to update that instance. See [the complete example](../examples/hello/src/hello.blood) and [its Python tests](../examples/hello/tests/test_hello.py).

## Build a wheel

```sh
fibrin build --release --sdist
```

Look under `dist/` for the compiled wheel and source archive. A compatible wheel installs without Blood, Clang or Fibrin. Standard CPython builds default to the 3.11 stable ABI. Free-threaded builds use the selected interpreter's ABI by default. See [packaging and compatibility](packaging.md) for portable Linux wheels, multiple interpreters and the shared 3.15 ABI.

## Choose a guide

| Goal | Guide |
| --- | --- |
| Choose Python names, defaults and argument kinds | [Public API and directives](bindings.md) |
| Pass dates, paths, numbers and containers | [Type conversions](types.md) |
| Expose records, methods, properties and enums | [Classes and enums](classes.md) |
| Raise or preserve Python exceptions | [Exceptions](errors.md) |
| Call Python and keep a callback alive | [Calling Python](objects.md) |
| Work with NumPy or borrow a numeric buffer | [Arrays and scientific Python](arrays.md) |
| Build a mixed package or include another Blood library | [Packaging](packaging.md) |
| Run a Blood program that imports Python | [Embedding Python](embedding.md) |
| Test properties or reproduce a failing seed | [Testing](testing.md) |
| Compare a port with a Python function | [Python references and saved cases](testing.md#compare-a-port-with-the-original-python-function) |
| Review API changes and skipped checks | [API inspection and compatibility](inspection.md) |
| Compare copying, borrowing and class reads | [Performance and memory](performance.md) |

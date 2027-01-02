# Testing Fibrin

## Verify your extension

Run [`fibrin inspect`](inspection.md) to preview which functions, array
formats and classes support generated checks. Use
`fibrin verify --fail-on-new-skips api.json` to guard that list in CI.

`fibrin verify` checks the generated bindings and stub syntax, runs the project's Blood tests, and builds a wheel from the same staged sources. It imports the native module from the unpacked wheel in an isolated interpreter before running Python tests. Projects without a Python suite get this import check too. With no Blood tests, the default command reports that and proceeds to the wheel. Selecting specific tests, an engine or `--blood-only` requires matching Blood tests.

```sh
fibrin verify examples/hello --engine both -- -q
fibrin verify examples/arrays --engine both
fibrin verify examples/arrays --blood-only --engine vm --seeds 10:20
fibrin verify examples/arrays --blood-only -k "squared length" --seed 12
```

Use `--engine native` to test compiled code, `--engine vm` for the interpreter or `--engine both` for compatible suites. The default lets Blood select the engine. `--release` optimizes native tests and the wheel. Use `fibrin test` for the Python stage alone.

Fibrin uses pytest when installed and otherwise runs unittest discovery in `tests/` or the project root. A pytest configuration can select other directories through `testpaths`. If pytest is missing, automatic discovery stops on function-style tests, pytest configuration, or files unittest would skip. A runner collecting zero tests fails, even on Python 3.11.

Set `test-runner = "pytest"` in `[tool.fibrin]` to use the same runner locally and in CI. Override it with `--runner pytest` or `--runner unittest`. Arguments after `--` go to that runner. Pytest uses `--import-mode=append` by default to keep the fresh wheel ahead of older builds in the checkout. Install your test dependencies in the selected environment before running either command.

New projects include a seeded Blood test. For shrinking and generated data, add `verify` to `test_deps` in the selected `package.blood` and keep `package.lock` with it. See the [example manifest](../examples/arrays/package.blood) and [properties](../examples/arrays/src/vectors_tests.blood). The first run needs the package available locally or online. After that, `--offline` prevents Blood from fetching dependencies.

`--seed` and `--seeds` select the runner's seeded tests. Pass that seed to `verify.property` explicitly. Its `trials` parameter controls the number of cases inside each seed. For a Blood runner failure with a `bt1_` replay token, run `fibrin verify --blood-only --replay TOKEN`. A witness reported by the `verify` library goes in its own `replay` option. Both engines can run the pure tests in the example. Use Python tests for callbacks and other interactions with a live interpreter.

## Compare Blood and Python

`fibrin verify --bindings` adds a check between the Blood tests and the Python suite. Fibrin builds a separate reference library from the staged Blood sources without the generated Python adapter. Two isolated processes call the reference library and the actual wheel on the same inputs. This works with a new project, without any extra test dependencies.

```sh
fibrin verify examples/hello --bindings
fibrin verify examples/arrays --binding scale_in_place --seed 42 --trials 100
fibrin verify tests/fixtures/errors --binding count --binding lookup
```

Use this on deterministic, service-free module functions that are safe to call repeatedly with arbitrary inputs. The check runs your native code. Process separation protects the runner from crashes, but gives each process your normal permissions. Use `--binding NAME` with Python names to limit coverage. The command reports unsupported exports and fails if none can be checked or if an explicitly named export is unsupported.

By default, each function gets 24 cases. These interleave fixed boundaries with draws from Blood's `std.Tape`, then check Python conversion failures separately. With binding checks enabled, `--seed` and `--trials` control the generated cases. Use `-k` and `--engine` to select ordinary Blood tests. Use a separate run for a Blood seed sweep or fuzzing.

- Inputs and outputs include fixed-width integers, booleans, floats, complex numbers, strings, bytes, simple options, vectors and numeric arrays. Floating-point values and both components of a complex number travel as bits. The comparison distinguishes signed zeros and accepts different NaN payloads.
- For a supported `fails` or `Result` error, Fibrin compares the Python exception type, message and declared public fields with the direct Blood failure. This includes rich failures with multiple concrete types and the platform-specific exception, error number and filename for `std.sys.IoError` and `std.os.Errno`.
- Borrowed slices exercise writable storage, guards, defaults, wrong dtypes, misalignment, readonly exports, overlap and buffer release on success and failure. Fibrin checks the shape and identity of a supplied output and compares any changes to it, even on failure.
- Install NumPy to check complex buffers, automatic allocation for `out=` and owned `py.Array` values. The generated inputs include transposed, reversed, broadcast and byte-swapped layouts. For an owned array, Fibrin checks that the caller's input stays unchanged and the result has independent, native-endian, C-contiguous storage. If the Blood function returns a shape that disagrees with the number of elements, the diagnostic includes both counts.
- Async calls, service requirements, callbacks, preconditions, variadic arguments, opaque failures and unsupported type combinations still need explicit tests. Classes require opt-in.

On a mismatch, Blood's `std.tape.ShrinkCursor` tries up to 128 reductions. Fibrin prints the failing call, difference and a `fibrin verify --replay fb1_…` command. Run it in the same project, or add the project path. A replay runs just that case, including after you fix the adapter. It checks the function signature and uses numeric choices from the token. Run the full suite again after the replay passes.

## Compare a port with the original Python function

When an algorithm changes, both the direct Blood call and the wheel can
agree on the wrong answer. Keep the original Python code in a test file.
In the [clock example](../examples/clock/README.md), `tests/reference.py`
contains this function.

```python
def frame_to_ns(frame, fps=60):
    return frame * 1_000_000_000 // fps
```

Name the exported Python function in the table header. Select an independent
callable from a project-relative Python file and optionally limit each
integer argument to an inclusive interval.

```toml
[tool.fibrin.verify.frame_to_ns]
reference = "tests/reference.py:frame_to_ns"
bounds = { frame = [0, 119], fps = [1, 240] }
```

```sh
fibrin verify --binding frame_to_ns --seed 42 --save-failure tests/fibrin/clock.json
```

The direct Blood and wheel checks still exercise the original boundaries
and invalid conversions. A second pass compares the wheel and direct Blood
result with Python inside the configured bounds. Omitted defaults are also
tested if they satisfy the bounds. Each callable receives independent
inputs. The check compares exact values, types, exceptions and exposed
fields, including mutable buffer contents. NumPy inputs are used for this
pass when available. Return the same object when a caller supplies `out=`.

The reference runs with the selected interpreter in a separate process,
with its own directory available for imports. It has your normal user
permissions. Only run trusted, deterministic references. Building a wheel
does not import them. Use `include` for any additional test helpers needed
in the source archive.

Rounding to nearest instead of down produces a report like this one.

```text
reference mismatch in frame_to_ns(frame=1)
Python reference  16666666
Direct Blood      16666667
Python wheel      16666667
```

Replay the printed `fr1_` token or run `fibrin verify --replay tests/fibrin/clock.json`.
The optional `--save-failure` file must be new. Its path is relative to the
extension project. Commit cases under `tests/fibrin/*.json` to run them
before fresh cases in `--bindings` or a matching `--binding` run. A replay
contains numeric choices and a signature fingerprint. The reference path,
callable and bounds come from the current project configuration. A change
to that contract invalidates the token, while a fix to either implementation
can be checked against the original case.

## Check a sequence of class methods

Start with a class by name. This exercises construction, default arguments,
method results and changes to public fields.

```sh
fibrin verify examples/hello --binding Counter --seed 42
```

To include the class in `--bindings` runs, add a table to `pyproject.toml`.
Choose the methods that are safe to invoke in arbitrary order. Without a
method list, Fibrin selects all ordinary instance methods and rejects an
unsupported one.

```toml
[tool.fibrin.verify.Counter]
methods = ["increment"]
steps = 6
```

Each trial starts with a fresh object. After each call Fibrin compares its
result and all public data fields against a direct Blood execution of the
sequence so far. A declared failure commits the receiver's changes. A trap
must preserve its previous state. The next method sees that same object.
A constructor failure is checked and ends the current sequence.
For iterators, `.None` from `__next__` must raise Python's `StopIteration`.
An in-place operator such as `__iadd__` with a Blood unit result must
return the original Python object.

Add `reference = "tests/reference.py:Counter"` to check an independent
Python class with the same constructor, methods, exception fields and
observable state. A mismatch prints the reduced sequence and an `fs1_`
token. Use `--save-failure` and `--replay` just as for a function.
If you save a case under `tests/fibrin/` with `--binding Counter`, the full
suite replays that case even without a class table. Add the table to generate
fresh sequences on every run.

The default is six steps per trial. Choose 1–16 steps within the 146-draw
replay limit. Keep sequences short for expensive methods because the Blood
side reconstructs the committed state on each step. Classes need a public
constructor, one or more readable data fields and service-free methods.
Scalars, simple options, bytes and vectors are supported. Use separate
tests for array arguments, property setters, callbacks, private invariants
and concurrency.

## Test Fibrin itself

The [error fixture](../tests/fixtures/errors/src/errors.blood) tests the same bindings from both languages. Its [property tests](../tests/fixtures/errors/src/errors_tests.blood) compare `fails` and `Result` and check the platform error numbers. A native [state model](../tests/fixtures/errors/src/handoff_tests.blood) checks that a saved kernel error can be taken exactly once, including after its slot is reused. The VM runs the portable properties. The in-memory filesystem and saved error slots require native execution.

```sh
fibrin verify tests/fixtures/errors --engine native --release
fibrin verify tests/fixtures/errors --engine vm --blood-only -k portable
python -m pytest -q tests/test_errors.py tests/test_rich_errors.py tests/test_stubs.py
```

The integration suite builds a real extension from [the core fixture](../tests/fixtures/core/src/core.blood), installs its wheel into a temporary directory, and imports it with the active interpreter. Run the suite in a virtual environment with Blood, Clang and CPython development headers available.

```sh
python -m pip install -e '.[test,numpy]'
PYTHONMALLOC=debug python -X dev -m pytest -q
```

On CPython 3.15 the fixture runs against both the default ABI and the dual stable ABI. The free-threaded jobs verify that import preserves GIL-off execution. The [workflow](../.github/workflows/ci.yml) also builds an sdist, exercises the embedder and checks stable-ABI imports.

## Lifetime and concurrency stress

The standalone stress test takes an unpacked wheel. This separates the build from the measurement and lets multiple interpreters exercise one binary. Use a new output directory for each build.

```sh
fibrin build tests/fixtures/core --release -o build/probe
python -m zipfile -e build/probe/*.whl build/unpacked
python -X dev tests/stress.py build/unpacked --seconds 60 --workers 4
```

The runner first checks that calls preserve the reference counts of immortal objects on CPython 3.12 and later. To exercise the cross-version case, build the probe with `-i 3.11` and run `tests/stress.py` with Python 3.14 against the same unpacked wheel.

Each worker constructs graphs containing Python callbacks, native objects, stored exceptions and enum variants. Workers also mutate a shared counter and cell. Every successful update must appear exactly once in the committed sequence. A borrow conflict is an expected outcome for overlapping updates. At the end of each batch the test releases the shared value, collects garbage and checks that every owner is gone. The runner prints the next random seed and the current Python block count each minute.

Use `--seed` and `--batch` to replay the same data. Thread scheduling still varies. A watchdog dumps tracebacks if a single batch stalls for two minutes. Do not use Python's `-O` flag, which disables assertions.

## Check native allocations with Valgrind

Run the unpacked probe with a GIL-enabled CPython build on Linux. The following command sends Python allocations to the system allocator and disables Blood's buffer cache. Otherwise Valgrind can report reusable blocks as lost because it cannot follow Blood's encoded cache links.

```sh
PYTHONMALLOC=malloc BLOOD_RT_NOCACHE=1 \
  valgrind --leak-check=full --show-leak-kinds=definite \
  --errors-for-leak-kinds=definite --error-exitcode=1 \
  python -P -s -S tests/stress.py build/unpacked --seconds 2 --workers 2 --batch 100
```

Use a CPython debug build for reference-count checks. Leave the caches enabled for performance measurements. The [native trap limitation](classes.md#snapshots-and-failures) still applies.

## Check the C bridge with Clang sanitizers

The following example uses Linux x86-64 and Clang's AddressSanitizer and UndefinedBehaviorSanitizer runtimes. It instruments the C support code and generated C adapter. The Blood archive and CPython have their own build settings.

```sh
CFLAGS="-g -fno-omit-frame-pointer -fsanitize=address,undefined" \
LDFLAGS="-fsanitize=address,undefined" \
  fibrin build tests/fixtures/core -r -i 3.15 --abi3t -o build/sanitized
python -m zipfile -e build/sanitized/*.whl build/instrumented
LD_PRELOAD="$(clang --print-file-name=libclang_rt.asan-x86_64.so)" \
ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 \
UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
  python3.15t -X dev tests/stress.py build/instrumented
```

This configuration disables process-wide leak detection because the host interpreter keeps global allocations. The weak-reference assertions check the object graphs directly.

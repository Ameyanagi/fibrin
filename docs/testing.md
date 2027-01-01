# Testing Fibrin

The integration suite builds a real extension from [the core fixture](../tests/fixtures/core/src), installs its wheel into a temporary directory, and imports it with the active interpreter. Run the suite in a virtual environment with Blood, Clang and CPython development headers available.

```sh
python -m pip install -e '.[test]'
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

Each worker constructs graphs containing Python callbacks, native objects, stored exceptions and enum variants. Workers also mutate a shared counter and cell. Every successful update must appear exactly once in the committed sequence. A borrow conflict is an expected outcome for overlapping updates. At the end of each batch the test releases the shared value, collects garbage and checks that every owner is gone. The runner prints the next random seed and the current Python block count each minute.

Use `--seed` and `--batch` to replay the same data. Thread scheduling still varies. A watchdog dumps tracebacks if a single batch stalls for two minutes. Do not use Python's `-O` flag, which disables assertions.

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

This configuration disables process-wide leak detection because the host interpreter keeps global allocations. The weak-reference assertions check the object graphs directly. Use a CPython debug build to inspect reference and allocator counters separately.

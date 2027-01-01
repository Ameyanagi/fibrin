# Embed Python in a Blood program

Use `fibrin run` while developing. Use `fibrin embed` to keep an executable. Both commands compile a native program, initialize the selected CPython runtime and call a Blood entry function.

## Start with one file

Save this as `greet.blood`. A namespace is optional for a standalone file.

```rust
pub fn run() needs { py.Python } fails { py.Error } {
    let argv = py.import_module("sys")?.getattr("argv")?
    let name = if argv.len()? > 1 { argv.at(1)?.as_str()? } else { "world" }
    let _ = py.builtin("print")?.call([py.string("Hello, $name!")?])?
}
```

```sh
fibrin run greet.blood -- Ada
fibrin embed greet.blood -r -o greet
./greet Ada
```

Each command that runs the program prints `Hello, Ada!`. For `run`, put program arguments after `--`, including any flags meant for your program. A single-file build uses just that file and Fibrin's runtime. The executable defaults to the file path without `.blood`.

## Share code with an extension

Pass a project directory or its `pyproject.toml`. Omitting the path selects the current directory. A project build includes its Blood sources, [package dependencies, native libraries and host service grants](packaging.md#use-an-existing-blood-package). The Python module's `requires-python` also applies to the executable.

```sh
fibrin run examples/hello -- Ada
fibrin embed examples/hello --release
./examples/hello/dist/hello Ada
```

The [entry function](../examples/hello/src/program.blood) calls [the same greeting](../examples/hello/src/hello.blood) that Python users import. `/// @py(skip)` keeps `run` out of the extension's Python API. The executable defaults to `dist/` followed by the last part of the module name. Use `-o` to choose a different path.

## Entry and exit

- Define `pub fn run()` in your configured namespace, or select a different name with `--entry start`.
- Take no parameters. Return `()` for success or a `u8`, `i32` or `i64` exit status in `0..255` inclusive.
- Use `needs { py.Python }` and `fails { py.Error }` when [calling Python](objects.md). Handle any other declared failures in Blood. An uncaught Python exception prints its traceback and normally exits with status 1. Python's `SystemExit` keeps its usual behavior.
- `py.module()` refers to `__main__`. Both `__main__.__file__` and `sys.argv[0]` point to the original Blood source file that defines the entry function.

## Choose an interpreter

Use `-i /path/to/venv/bin/python` to select an environment. Install Python dependencies in that environment. The directory containing the entry source is prepended to `sys.path` unless `PYTHONSAFEPATH=1` is set. The program keeps the caller's working directory.

Fibrin prefers a shared CPython library. A build with only a static `libpython` archive also needs its native link dependencies. Both kinds of executable use the selected installation for the standard library and Python extension modules. Keep that installation available at the original path. Rebuild when moving to another interpreter or machine.

# Exceptions and recoverable errors

Python callers use ordinary `try` and `except`. A Blood function can report a problem with `fails { E }` or return `Result<T, E>`. Both forms raise a Python exception on failure and return the value directly on success.

Inspect a function with `help(module.function)` to see declared exception classes and public attributes. The same information is present in the generated Python stub for editor hovers. An explicit `@py(error="...")` override suppresses the original fields. Exceptions from callbacks and runtime traps can also propagate.

## Enable rich errors

Add this setting to the extension's `pyproject.toml` and rebuild the wheel.

```toml
[tool.fibrin]
rich-errors = true
```

Declare a Python exception once on the Blood type. Here the Python class is `InputError`, its base is `ValueError` and `code` carries the rejected count.

```rust
/// The input failed validation.
/// @py(exception="ValueError", name="InputError")
pub struct Invalid { message: str, code: i64 }

pub fn count(n: i64) -> i64 fails { Invalid } {
    if n < 0 { fail Invalid { message: "expected a non-negative count", code: n } }
    n
}

pub fn result_count(n: i64) -> Result<i64, Invalid> { try count(n) }
```

Both functions give the caller the same error. The [compiled example](../tests/fixtures/errors/src/errors.blood) exports them from `fibrin_errors`.

```python
from fibrin_errors import InputError, count, result_count

assert result_count(4) == 4
try:
    count(-3)
except InputError as error:
    print(error)       # expected a non-negative count
    print(error.code)  # -3
```

The setting defaults to `false`. With the default, the annotation still creates `InputError` and supplies the message. Extra fields stay in Blood, all variants of a mapped enum raise its parent class, and standard failures use the fallback rules below.

**Before enabling this on an existing package**, review public fields for sensitive data and mark any you want to hide. Check code that catches `RuntimeError` for file or parsing failures, or uses `type(error) is LookupIssue`. A catch such as `except LookupIssue` also matches its new subclasses.

### Choose the public details

- A visible `message: str` supplies `str(error)` and the single argument in `error.args`. Other public strings, booleans, signed and unsigned integers through 64 bits, `f32`, `f64` and `Option` of those scalars become attributes. An absent value becomes `None`.
- Use `priv` or `/// @py(skip)` on a struct field to exclude it, including a message. Rename a field with `/// @py(name="status")`. Fibrin rejects duplicate names and members that conflict with the exception base, such as `args`, `add_note` and `OSError.filename`.
- Collections, nested records and Python handles stay in Blood. A field named `cause` is ordinary data. Use `with_cause` to chain exceptions.
- Python can also construct `InputError("manual")`. It has no Blood payload, so `code` defaults to `None` and the generated stub declares `code: int | None`.

### Catch an enum variant

```rust
/// @py(exception="LookupError")
pub enum LookupIssue {
    Absent
    Index(i64)
    Range(i64, i64)
    Expired { id: u64, temporary: bool }
}
```

Each variant is a nested exception class. Use a specific catch for the case you can handle and the parent for the rest.

```python
from fibrin_errors import LookupIssue, lookup

try:
    lookup(5)
except LookupIssue.Expired as error:
    print(error.id, error.temporary)
except LookupIssue as error:
    match error:
        case LookupIssue.Range(low, high):
            print(low, high)
        case _:
            raise
```

Named payloads use their field names. A single positional value is `value`. Several use `item0`, `item1` and so on. A named `message: str` or a single string supplies the message. Otherwise the message includes the variant name and primitive values, with `...` for complex payloads. You can rename a variant with `@py(name="...")`. Nested classes support pickling, positional patterns and `e.matches("LookupIssue.Expired")?` in Blood.

### Standard Blood failures

With rich errors enabled, Fibrin recognizes the following types without an annotation.

| Blood type | Python exception | Information available |
| --- | --- | --- |
| `std.sys.IoError` | `OSError` or a subclass | Platform `errno`, `strerror` and `filename` when available |
| `std.os.Errno` | `OSError` or a subclass | Raw error number and system message |
| `std.Malformed` | `ValueError` | Byte offset in the message |
| `std.json.Bad` | `ValueError` | Blood's formatted JSON diagnostic |
| `std.NotFound` | `LookupError` | `not found` |
| `std.Overflow` | `OverflowError` | `arithmetic overflow` |
| `std.DivByZero` | `ZeroDivisionError` | `division by zero` |

For example, `std.sys.Fs.read_text` can fail with either `std.sys.IoError` or `std.Malformed`. Python can catch `FileNotFoundError` for a missing file and `ValueError` for invalid text. CPython chooses the `OSError` subclass from the platform number. `Other { code }` keeps the original number. `UnexpectedEof` has no number, so Fibrin includes any path in the message and leaves `errno` and `filename` unset.

## Choose the exception and message

1. A `py.Error` always propagates unchanged, including an exception raised by a Python callback.
2. `@py(error="IndexError")` on a function selects that exact class for other errors. The original message is preserved and Fibrin omits the mapped type's fields. A new non-builtin name creates a module exception derived from `Exception`.
3. An explicit `@py(exception="...")` on a type selects the class or, with rich errors, its nested variant.
4. Recognized standard errors use the table above when enabled. Other types use the fallback rules below. Fibrin only creates custom exception classes you declare.

Use `@py(show_error)` to format a declared Blood failure with its `std.Show` implementation. It keeps the selected class and any mapped fields. A standard `OSError` uses Python's normal formatting so the filename appears once. Without rich errors, `show_error` requires one Blood failure type.

Rich errors support mixed `fails` clauses with local structs, local enums, recognized standard types and `py.Error`. Fibrin generates a separate catch for each known shape. If an opaque dependency error cannot be separated from `py.Error` or formatted in a mixed `show_error` clause, catch that error inside Blood first.

## Raise a Python exception

Use `fails { py.Error }` for a function with a Python-facing error. Creating an error is pure Blood code, so it also works with `@py(nogil)`. Fibrin raises the Python exception after reattaching to the interpreter.

```rust
pub fn item_count(n: i64) -> u64 fails { py.Error } {
    if n < 0 { fail py.value_error("expected a non-negative count") }
    n.to_u64()
}
```

`py.exception("Name", message)` looks for a Python exception class on the current module, then in `builtins`. Shorthands include `value_error`, `type_error`, `index_error`, `key_error`, `overflow_error`, `attribute_error`, `import_error`, `os_error`, `not_implemented_error`, and `runtime_error`. Use `py.stop_iteration()` to terminate iteration without an argument.

Detached code carries only owned Blood data. On a borrowed kernel failure, Fibrin reattaches to Python and releases all buffer exports before constructing the exception or assigning its fields. If a Python constructor or attribute setter raises, that exception reaches the caller.

## Return results in collections

`Result<T, E>` converts to `T` on success. The first failure stops the conversion and raises an exception. This also applies inside options, tuples and collections. `Result<(), str>` returns `None` on success. A string error defaults to `RuntimeError`. Other unmapped result errors use `std.Show`, with a generic message for `()`.

For a `fails` clause without a mapping, the default is `RuntimeError` with a generic message such as `count failed`. With rich errors disabled, a clause that includes `py.Error` requires explicit mappings for the remaining types. You can also handle them inside Blood.

## Keep the original exception

Propagate a failed Python operation with `?` to preserve the exception object, type and traceback. You can also catch the error in Blood and raise a new one with the original as its cause.

```rust
pub fn invoke(callback: py.Object) -> py.Object needs { py.Python } fails { py.Error } {
    callback.call([]) catch {
        e => {
            let error = py.value_error("validation failed").with_cause(e)?
            fail error.with_note("while calling the validator")?
        },
    }
}
```

| Method | Result |
| --- | --- |
| `e.matches("LookupError")?` | Match the named exception class or a subclass |
| `e.describe()?` | Request a display string, including Python's `__str__` for captured errors |
| `e.type_object()?` | Get the Python exception class |
| `e.value()` | Access the captured Python instance, if one exists |
| `e.as_object()?` | Get the Python instance or construct one from a Blood error |
| `obj.as_error()?` | Require an exception instance and wrap it as `py.Error` |

A `py.Error` used as an argument, a field or a normal return value represents a Python `BaseException` instance. Only a failure or `.Err` raises it. Stored exceptions in exported structs keep their Python identity and participate in cycle collection. They can retain traceback frames, so release them when you no longer need them.

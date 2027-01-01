# Exceptions and recoverable errors

## Raise a Python exception

Use `fails { py.Error }` for a function with a Python-facing error. Creating an error is pure Blood code, so it also works with `@py(nogil)`. Fibrin raises the Python exception after reattaching to the interpreter.

```rust
pub fn item_count(n: i64) -> u64 fails { py.Error } {
    if n < 0 { fail py.value_error("expected a non-negative count") }
    n.to_u64()
}
```

`py.exception("Name", message)` looks for a Python exception class on the current module, then in `builtins`. Shorthands include `value_error`, `type_error`, `index_error`, `key_error`, `overflow_error`, `attribute_error`, `import_error`, `os_error`, `not_implemented_error`, and `runtime_error`. Use `py.stop_iteration()` to terminate iteration without an argument.

## Map a Blood error type

Declare the exception on a struct or enum once. It applies to `fails` and `Result` in every exported function. A `message: str` field supplies the Python message.

```rust
/// The input failed validation.
/// @py(exception="ValueError", name="InputError")
pub struct Invalid { message: str, code: i64 }

pub fn validate(n: i64) -> Result<i64, Invalid> {
    if n < 0 { return .Err(Invalid { message: "negative value", code: n }) }
    .Ok(n)
}
```

From Python, `validate(-1)` raises `InputError("negative value")`. Catch it by its own type or its base `ValueError`. The other struct fields remain in Blood.

An enum can have unit variants, positional payloads and named fields. Fibrin uses a string payload or a named `message: str` when present. Otherwise the message includes the variant name and any primitive values. Complex fields appear as `...`. See the [working example](../tests/fixtures/core/src/errors.blood).

Use `@py(error="IndexError")` on a function to override its Blood error mapping. A new non-builtin name creates a module exception derived from `Exception`. A function with one non-Python failure type can add `@py(show_error)` to use its `std.Show` implementation.

## Return results in collections

`Result<T, E>` converts to `T` on success. The first failure stops the conversion and raises an exception. This also applies inside options, tuples and collections. `Result<(), str>` returns `None` on success. A string error defaults to `RuntimeError`. Other unmapped result errors use `std.Show`, with a generic message for `()`.

For a `fails` clause without a mapping, the default is `RuntimeError` with a generic message. If the clause includes `py.Error` as well, map the remaining types explicitly or catch them in Blood so Python exceptions can propagate intact.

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

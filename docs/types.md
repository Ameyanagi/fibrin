# Type conversions

Put the Blood type in a public signature. Fibrin converts the Python arguments, runs the Blood function and converts the result. Conversions happen while attached to Python, including for functions marked `@py(nogil)`.

```rust
/// @py(nogil)
pub fn total(a: std.bigint.BigInt, b: std.bigint.BigInt) -> std.bigint.BigInt {
    a.add(b)
}

/// @py(record, frozen)
pub struct Appointment {
    id: std.Uuid
    start: std.time.Timestamp
    length: std.time.Duration
    path: std.path.OsPath
}
```

```python
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

assert total(2**300, -(2**300)) == 0
visit = Appointment(uuid4(), datetime.now(timezone.utc), timedelta(minutes=15), "notes.txt")
assert visit.path == Path("notes.txt")
```

## Values

| Blood | Python | Details |
| --- | --- | --- |
| `()` | `None` | Return only |
| `bool` | `bool` | Only `True` and `False` |
| `i8` through `i64` and `u8` through `u64` | `int` | Accept `__index__`, reject booleans, check the target range |
| `std.bigint.BigInt` | `int` | Signed, arbitrary precision. Conversion uses hexadecimal and leaves the interpreter's [decimal digit limit](https://docs.python.org/3/library/stdtypes.html#integer-string-conversion-length-limitation) unchanged |
| `f32` and `f64` | `float` | Python numeric conversion, with narrowing for `f32` |
| `py.Complex` | `complex` | `real` and `imag` are `f64`. Accepts `__complex__` and real numbers |
| `str` | `str` | UTF-8 including embedded zeroes. Unpaired surrogates raise `UnicodeEncodeError` |
| `Vec<u8>`, `[u8]` and `std.bytes.Bytes` | `bytes` | Copy byte data. Use `py.Buffer` to access an exporter's storage |
| `py.Buffer` | Buffer provider | Input only. The export stays pinned for the current call |
| `py.Array<T>` | `numpy.ndarray` | Copy a typed buffer into owned storage. See [numeric arrays](arrays.md) |
| `std.Uuid` | `uuid.UUID` | Both directions use the canonical UUID text internally |
| `std.path.OsPath` | `pathlib.Path` | Also accepts `str`, `bytes` and `os.PathLike` arguments |
| `py.Slice` | `slice` | `start`, `stop` and `step` are `Option<i64>`. Use `s.indices(length)?` to resolve them |
| `py.Object` | Any Python value | Preserve identity. See [object lifetime](classes.md#identity-and-lifetime) |
| `py.Error` | `BaseException` | Use as a value or [raise it](errors.md) |

Paths cross the boundary as filesystem bytes via [`os.fsencode` and `os.fsdecode`](https://docs.python.org/3/library/os.html#os.fsencode). This preserves non-UTF-8 names on Unix. The resulting `Path` applies the normal `pathlib` handling of redundant separators and `.` components. Return `Vec<u8>` when you need the exact bytes.

## Buffer access

Use `py.Buffer` to inspect or change an existing export. `nbytes()`, `itemsize()`, `ndim()`, `format()`, `readonly()`, `shape()` and `strides()` describe the view. Strides are signed byte counts. `contiguous()` checks C order and `fortran_contiguous()` checks Fortran order.

```rust
pub fn patch(data: py.Buffer, offset: u64, value: u8) needs { py.Python } fails { py.Error } {
    data.set(offset, value)?
}
```

`get` and `set` access a byte. `read(offset, mut out)` and `write(offset, data)` copy a range of bytes. These four operations require C-contiguous storage and check bounds. `to_bytes()` copies any layout in logical C order, including reversed views.

An input view starts with a read request. On the first write Fibrin requests a writable export and checks that the layout still matches. If the exporter allows only one view, take a `py.Object` argument and use `o.buffer_mut()?` to ask for write access immediately. `o.buffer()?` behaves like a `py.Buffer` argument.

Each export ends when its [scope](objects.md) closes. Call `data.release()?` to end it sooner, for example before calling Python code that resizes a `bytearray`. Releasing a view invalidates every copy of that view, including pins. Further access raises `ReferenceError`. A live export keeps storage valid, but does not stop other threads from changing the data. Synchronize concurrent writers.

## Dates, times and intervals

| Blood | Python | Semantics |
| --- | --- | --- |
| `std.time.Date` | `datetime.date` | Calendar date only. A datetime must be converted explicitly with `.date()` |
| `std.time.TimeOfDay` | `datetime.time` | No timezone or fold flag |
| `std.time.DateTime` | `datetime.datetime` | A naive civil time with `fold=0`. An input with `utcoffset() is None` is naive. The output has `tzinfo=None` |
| `std.time.Timestamp` | `datetime.datetime` | An aware datetime. The result represents the same instant in UTC |
| `std.time.Duration` | `datetime.timedelta` | Signed elapsed time |

An [aware datetime](https://docs.python.org/3/library/datetime.html#aware-and-naive-objects) carries the offset needed to identify an instant. `Timestamp` converts to UTC before calculating nanoseconds from the Unix epoch. `DateTime` keeps wall-clock fields. Fibrin rejects conversions that would silently discard timezone or fold information.

Blood stores timestamps and durations as signed 64-bit nanoseconds. The largest magnitude Python interval that fits is 9,223,372,036,854,775 microseconds. Outside this range Fibrin raises `OverflowError`. Python's standard datetime values have microsecond precision. A Blood value with a fractional microsecond raises `ValueError` on return. Round explicitly in Blood if your application permits it.

## Collections and classes

| Blood | Python result | Python input |
| --- | --- | --- |
| `Option<T>` | `T` or `None` | A value of `T` or `None` |
| `(A, B, ...)` | `tuple` | A tuple of the declared length |
| `Vec<T>` or `[T]` | `list` | An iterable, except the byte special case. `Vec<str>` rejects a bare `str`. Pass `iter(text)` to split it into characters |
| `Set<T>` | `set` | An iterable of elements |
| `Map<K, V>` | `dict` | A `dict` or `collections.abc.Mapping`, iterated over its keys |
| A public struct | A native class | An instance of the same class or an allowed subclass |
| A fieldless enum | `enum.Enum` or `enum.IntEnum` | A member of that enum |
| An enum with payloads | A nested native class | A [variant](classes.md#enums) of the enum |
| `Result<T, E>` | `T` or [an exception](errors.md) | Return only |

Types can be nested. For example, `Vec<Option<(i32, str)>>` becomes `list[tuple[int, str] | None]`. An outer `Option` uses Python's `None` as its sentinel, so nested options cannot distinguish `.None` from `.Some(.None)` on the Python side.

See the [conversion fixture](../tests/fixtures/core/src/conversions.blood) and [Python tests](../tests/test_conversions.py) for runnable examples.

# Calling Python from Blood

Declare `needs { py.Python } fails { py.Error }` on a function that calls Python. A `py.Object` can refer to any Python object. Passing it through preserves identity. Use `?` to propagate a Python exception with its original traceback.

```rust
pub fn square_root(x: f64) -> f64 needs { py.Python } fails { py.Error } {
    let math = py.import_module("math")?
    math.method("sqrt", [py.float(x)?])?.as_f64()?
}
```

| Operation | Blood |
| --- | --- |
| Access the extension or the embedded main module | `py.module()?` |
| Load a builtin or module | `py.builtin("sorted")?`, `py.import_module("pathlib")?` |
| Construct values | `py.none()?`, `py.int(42)?`, `py.string("key")?`, `py.dict()?` |
| Construct a list or tuple | `py.list([a, b])?`, `py.tuple([a, b])?` |
| Convert a numeric iterable to a vector | `obj.as_numbers<i32>()?` |
| Build a list of numbers | `py.number_list<f64>(values)?` |
| Read an attribute or item | `obj.getattr("name")?`, `obj.get(key)?`, `obj.at(-1)?` |
| Change or remove a value | `obj.setattr("name", v)?`, `obj.set(k, v)?`, `obj.delete(k)?` |
| Invoke a callable | `f.call([arg])?`, `f.call_kw([arg], kwargs)?` |
| Invoke a method | `obj.method("read", [])?`, `obj.method_kw("open", [], kwargs)?` |
| Compare by identity or equality | `obj.is_same(other)?`, `obj.equals(other)?` |
| Convert a value | `obj.as_str()?`, `obj.as_i64()?`, `obj.as_f64()?`, `obj.as_bytes()?` |

Use `as_numbers<T>` for an iterable of Python values and `as_array<T>` for a typed buffer with shape information. Both support signed and unsigned integers, floats, `bool` and `py.Complex`. A `Vec<u8>` in a public signature maps to Python `bytes`. To work with a list of small integers instead, use `as_numbers<u8>` and `number_list<u8>` explicitly.

## Keep a long loop small

An extension call owns its temporary Python handles until the call finishes. An embedded program runs in a single outer call, which may last hours. Set a checkpoint after creating the iterator. Release it after consuming each item to let Python reclaim that item's temporary objects immediately.

```rust
pub fn total(values: py.Object) -> i64 needs { py.Python } fails { py.Error } {
    let it = values.iter()?
    let mark = py.checkpoint()
    let sum = 0i64
    while true {
        let .Some(item) = it.next()? else { break }
        sum += item.as_i64()?
        mark.release()?
    }
    sum
}
```

`mark.release()?` leaves the checkpoint itself valid. It invalidates unpinned handles created after it. Using an expired handle raises `ReferenceError` even if another object has reused its storage. To keep one result, save the handle returned by `item.pin()?` before releasing the checkpoint. The saved handle lasts until the end of this call. Pinning every value will keep every value alive.

Generated collection conversions manage checkpoints automatically. A `Vec<i64>` keeps the converted numbers. A `Vec<(i64, py.Object)>` also keeps the referenced Python objects, while the intermediate Python tuples can be reclaimed. For data that should outlive a call, see [native fields and cycle collection](classes.md#identity-and-lifetime).

## Callbacks and threads

A Python callback may call back into the extension. Each nested call gets its own frame. If a greenlet suspends a callback, finish that callback before entering the same extension on another greenlet on that thread. Fibrin rejects overlapping stacks with `RuntimeError` because Blood's active trap handler belongs to the suspended stack.

Use `@py(asyncio)` for a function or regular method that should run on an asyncio worker. Combine it with `nogil` for a computation that uses no Python services. The worker owns the temporary handles. Cancelling the awaitable does not interrupt work that has already started.

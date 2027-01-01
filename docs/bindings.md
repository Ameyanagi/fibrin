# Design the Python API

Fibrin reads the checked Blood interface. A public function, constant, struct or enum in the configured namespace becomes part of the Python module. Public methods on exported structs and data enums become Python methods. Use concrete types at the boundary. Generic helpers and code in internal namespaces can stay in Blood.

## Select what to export

```rust
namespace pricing

pub const RATE: i64 = 7

/// Multiply a price by the rate.
/// @py(name="charge", signature="(price, /, *, tax=0)")
pub fn apply(n: i64, extra: i64) -> i64 { n * RATE + extra }

/// @py(skip)
pub fn helper(n: i64) -> i64 { n * 2 }
```

```python
import inspect
import pricing

assert pricing.charge(5, tax=2) == 37
assert str(inspect.signature(pricing.charge)) == "(price, /, *, tax=0)"
assert pricing.charge.__doc__ == "Multiply a price by the rate."
assert pricing.RATE == 7
assert not hasattr(pricing, "helper")
```

Put each `@py` directive on its own `///` line. Other documentation becomes the Python docstring. Use `@py(name="...")` to rename an export and `@py(skip)` to keep a public Blood declaration out of Python. Fibrin strips Blood's `r#` prefix and adds a trailing underscore to Python keywords. Renamed exports must be valid Python identifiers and unique within their scope.

For a larger Blood library, opt in to each binding in `pyproject.toml`.

```toml
[tool.fibrin]
explicit = true
```

Now only public declarations with `/// @py` or `/// @py(...)` are exported. In the example, add `/// @py` to `RATE` to keep that constant in Python. Mark a type and each method you want to export. A marked struct still exposes its public fields by default. Use `priv` or `@py(skip)` on an individual field to hide it.

## Signatures and defaults

The default signature uses Blood names and defaults. Trailing `Option<T>` parameters without an explicit default receive `None`. Use `@py(kw_only)` to make every explicit parameter keyword-only. For finer control, provide the full Python signature in parentheses.

```rust
/// @py(signature="(first, *rest, scale=2, **named)")
pub fn collect(first: i64, rest: Vec<i64>, scale: i64, named: Map<str, i64>) -> i64 {
    let n = first
    for v in rest { n += v }
    for k in named.keys_view() { n += named.get(k) ?? 0 }
    n * scale
}
```

In Python, `collect(1, 2, 3, scale=4, a=5, b=6)` returns `68`.

| Syntax | Meaning |
| --- | --- |
| `(x, /, y)` | `x` is positional-only. `y` accepts either spelling. |
| `(x, *, y)` | `y` must be passed by keyword. |
| `*args` | Collect extra positional arguments as `Vec<T>` or a tuple in `py.Object`. |
| `**kwargs` | Collect extra keywords as `Map<str, T>` or a dictionary in `py.Object`. |

Parameters map by position. Omit the receiver of an instance or class method. Keep types in the Blood declaration. A custom signature supplies its own defaults, including for optional arguments. It accepts literal integers, finite floats, strings, booleans and `None` for options. For computed defaults, leave the default in Blood and use the inferred signature. Fibrin displays `...` when it cannot represent a Blood default as a Python literal.

## Classes and properties

```rust
/// @py(name="Quote")
pub struct Offer { priv price: i64 }

/// @py(constructor, kw_only)
pub fn Offer.create(price: i64) -> Offer { Offer { price } }

/// @py(getter="total")
pub fn Offer.amount(o: Offer) -> i64 { helper(o.price) }
```

With the `helper` above, `Quote(price=7).total` returns `14`.

| Directive or convention | Behavior |
| --- | --- |
| `Type.new`, `Type.__new__` or `@py(constructor)` | Construct a native instance. Return the type or a `Result` containing it. |
| First parameter of the owning type | Instance method. Use `mut` to update the receiver. |
| No receiver or `@py(staticmethod)` | Static method. Use the directive when the first explicit argument is of the owning type. |
| `@py(classmethod)` | Receive the Python class in the first `py.Object` parameter. |
| `@py(getter)` and `@py(setter)` | Derive the property name from `get_x` and `set_x`, or give an explicit name. A setter takes a mutable receiver and one value and returns `()`. |
| `@py(readonly)` | Expose a field without a setter. |
| `@py(frozen)` | Disable field setters and mutable instance methods. |
| `@py(record)` | Derive value semantics for a public-field constructor. Add `order` for ordering and `kw_only` for keyword-only construction. |
| `@py(dict)` or `@py(subclass)` | Enable extra instance attributes or Python subclasses. |
| `@py(int_enum)` | Expose a fieldless enum as `enum.IntEnum`. |

Python operations such as `len(x)`, `x[i]` and `x + y` use the corresponding special methods. See the [class and enum guide](classes.md) and [protocol examples](../tests/fixtures/core/src/protocols.blood).

## Execution and errors

| Directive | When to use it |
| --- | --- |
| `@py(nogil)` | Detach during native work. The body cannot require `py.Python`. |
| `@py(asyncio)` | Return an awaitable via `asyncio.to_thread` for a regular function or method. Combine with `nogil` for native computation. |
| `@py(borrow)` | Lend contiguous numeric buffers to a service-free function or static method. See the [slice restrictions](arrays.md#zero-copy-numeric-loops). |
| `@py(exception="ValueError")` | Register a struct or enum as a Python exception based on the named class. |
| `@py(error="IndexError")` | Choose a Python exception for a function's Blood errors. |
| `@py(show_error)` | Format a single non-Python failure type with `std.Show`. |

Use [declared failures](errors.md) for expected errors, including validation of user inputs. Use the [Python object API](objects.md) for callbacks. For filesystem access or native libraries, select a [Blood package with the required grants](packaging.md#use-an-existing-blood-package).

## Module initialization

One module-level function may use `@py(init)`. It takes no arguments, returns `()` and runs during import after the types and constants have been registered. A declared failure fails the import. The function itself stays out of the Python namespace.

```rust
/// @py(init)
pub fn initialize() needs { py.Python } fails { py.Error } {
    let m = py.module()?
    m.setattr("ready", py.boolean(true)?)?
}
```

Fibrin adds `__version__` from project metadata. Generated stubs cover the declared interface. An attribute added dynamically at import time, such as `ready`, needs a handwritten annotation if Python type checkers should see it.

## Check the result

Run `fibrin check` to type-check the generated code and validate the stub syntax. Run `fibrin stubgen` to inspect the `.pyi` file in `dist/`. Build a wheel and exercise both languages with [`fibrin verify`](testing.md). The [explicit API test](../tests/test_api.py) compares a module's signatures, docstrings and exported names against its generated stub.

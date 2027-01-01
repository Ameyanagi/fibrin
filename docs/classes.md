# Native classes, records and enums

## Choose a constructor

Public struct fields become Python properties. A struct whose fields are all public gets an automatic constructor in declaration order. Trailing `Option<T>` fields default to `None`. Use `@py(kw_only)` on a struct to require keywords. A field can have its own `@py(name="...")` or `@py(readonly)` directive.

```rust
/// @py(record, frozen, order, kw_only)
pub struct Ticket {
    /// @py(name="serial")
    number: u64
    zone: str
    memo: Option<str>
}
```

```python
first = Ticket(serial=1, zone="A")
second = first.__replace__(serial=2)
assert first < second
assert repr(first) == "Ticket(serial=1, zone='A', memo=None)"
```

For a private or skipped field, supply a constructor such as `Type.new` or mark a factory method with `@py(constructor)`. Constructor parameters support the same defaults and `@py(signature="...")` syntax as other functions. A constructor can fail during validation. A type without a constructor can still be returned by Blood functions.

```rust
pub struct Quantity { priv n: i64 }

pub fn Quantity.new(n: i64) -> Quantity fails { py.Error } {
    if n < 0 { fail py.value_error("negative quantity") }
    Quantity { n }
}

/// @py(getter)
pub fn Quantity.get_value(q: Quantity) -> i64 { q.n }

pub fn Quantity.add(mut q: Quantity, n: u64) { q.n += n.to_i64() }
```

In Python, `q = Quantity(4)` gives a read-only property `q.value`. The method `q.add(3)` changes it to `7`. Make a property writable by defining a `@py(setter)` method named `set_value` with a `mut` receiver and one parameter. A setter returns `()`.

## Records

Use `@py(record)` with an automatic constructor to derive common Python behavior from public fields.

- `repr(obj)` includes the qualified class name and Python field names. A custom `__repr__` takes precedence.
- `==` compares values of the same concrete class. Add `order` for lexicographic ordering. A mutable record is unhashable. A frozen record can be hashed if its values are hashable.
- `obj.__replace__(field=value)` constructs a new instance, keeping the other field values. Python 3.13 and newer also provide `copy.replace(obj, field=value)`.
- `pickle` protocols 2 and newer reconstruct the instance with keyword arguments. Keep the module, class and field names stable if you persist pickled instances. Pickle data must come from a trusted source.
- `frozen` prevents field assignment and `mut` methods. It leaves any nested Python objects free to change. Extra attributes enabled by `dict` do not take part in equality, hashing, or replacement.

An ordinary struct can opt into `frozen` and `kw_only` independently of `record`. Both ordinary and record constructors provide `__match_args__` for their positional fields.

## Enums

A fieldless enum maps to Python's `enum.Enum`. Choose `@py(int_enum)` for `enum.IntEnum`. Members receive values starting at 1 in declaration order. Use `@py(name="...")` on an individual variant to change its Python name.

If any variant carries a value, every variant gets a frozen native record class under the enum. The base is useful as a type annotation and for `isinstance`. Construct a variant directly.

```rust
pub enum Message {
    Ping
    Text(str)
    Pair(str, i64)
    Move { x: i64, y: i64 }
}

/// @py(getter)
pub fn Message.get_is_ping(m: Message) -> bool { m is .Ping }

pub fn echo(m: Message) -> Message { m.clone() }
```

| Python constructor | Fields |
| --- | --- |
| `Message.Ping()` | No fields |
| `Message.Text("hi")` | `value` |
| `Message.Pair("a", 3)` | `item0` and `item1` |
| `Message.Move(1, y=2)` | `x` and `y` |

```python
assert echo(Message.Ping()).is_ping
assert echo(Message.Text("hi")).value == "hi"
match echo(Message.Move(1, y=2)):
    case Message.Move(x, y):
        assert (x, y) == (1, 2)
```

Methods on the enum are shared by its variants. Instance methods take a read-only receiver. A method returning a different variant creates a new Python value. [The fixtures](../tests/fixtures/core/src/variants.blood) include class methods, static factories, custom names, optional fields and stored Python objects.

## Identity and lifetime

Converting a native class argument to its Blood struct takes a snapshot. Returning that struct creates a Python instance with the same Blood values. To keep the exact Python object, accept or return `py.Object`. Within a method, `py.receiver()?` gives the current Python receiver.

Use `py.Object` and `py.Error` fields to retain Python objects and exceptions between calls. Fibrin traces fields through supported collections, both branches of `Result`, and nested structs and enum payloads in the binding namespace. The nested types may be private or marked `@py(skip)`. A `py.Buffer` is valid only for the current call. Store its owner as `py.Object` and use `.buffer()?` to acquire a fresh view.

Every native instance supports weak references. Add `@py(dict)` to allow arbitrary Python attributes or `@py(subclass)` to allow Python subclasses.

## Snapshots and failures

Read methods can overlap, including callbacks that reenter Python. A method sees the receiver as it was when the borrow began. Fibrin shares immutable storage for receivers and direct read-only arguments containing strings and collections. Looking up one element or passing a large instance to a function that reads its length takes no additional copy of the collection. A `move` argument, a class inside a converted container or an instance returned to Python needs its own value. Returning a whole list still converts all its elements.

An automatically generated field setter converts the new value before taking the write lock. For example, assigning `samples.values = []` to a vector field discards the old vector without copying its elements. The new snapshot preserves the remaining fields, including private and skipped fields. A failed conversion leaves the field unchanged.

A `mut` call takes an exclusive borrow and works on a copy. It commits the new value on success and on a declared failure. A conflicting borrow raises `RuntimeError` immediately. Readers that already have a snapshot can finish on the old value. Use a Python lock to serialize competing writers.

A checked trap, such as an out-of-bounds index, leaves the previous value in place. Fibrin releases the Python references and borrow guards. Blood 0.0.30 can skip cleanup of live Blood values on a native trap, including the receiver snapshot. For recoverable errors, validate inputs and use `fails` or `Result`. For example, check an index before indexing a vector.

```blood
pub struct Samples { values: Vec<f64> }

pub fn Samples.at(s: Samples, i: u64) -> f64 fails { py.Error } {
    if i >= s.values.len() { fail py.index_error("sample index out of range") }
    s.values[i]
}
```

Ordinary Blood recursion also uses the native stack. Use a loop or impose a depth limit when processing untrusted recursive inputs.

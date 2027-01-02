"""Interpret raw Blood outcomes independently of Fibrin's generated error adapters."""

from __future__ import annotations

import errno
import json
import math
import struct
from typing import Any

from .cases import from_bits
from .plan import FLOATS, INTS, SCALARS, Binding, Value


def _same(a: Any, b: Any) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, float):
        return (math.isnan(a) and math.isnan(b)) or struct.pack("d", a) == struct.pack("d", b)
    return bool(a == b)


def _equal(spec: Value, a: Any, b: Any) -> bool:
    if spec.element not in FLOATS | {"py.Complex"} or a is None or b is None:
        return _same(a, b)
    if spec.kind == "array":
        return a[0] == b[0] and _equal(Value("vector", spec.element), a[1], b[1])
    if spec.kind in ("slice", "vector"):
        return len(a) == len(b) and all(
            _equal(Value("scalar", spec.element), x, y) for x, y in zip(a, b, strict=True)
        )
    if spec.element == "py.Complex":
        return all(_equal(Value("scalar", "f64"), a[k], b[k]) for k in ("real", "imag"))
    return a == b or (
        math.isnan(from_bits(a, spec.element)) and math.isnan(from_bits(b, spec.element))
    )


def _type(spec: Value, value: Any) -> str:
    if value is None:
        return "NoneType"
    if spec.kind in ("bytes", "vector", "array"):
        return {"bytes": "bytes", "vector": "list", "array": "ndarray"}[spec.kind]
    if spec.element in INTS:
        return "int"
    if spec.element in FLOATS:
        return "float"
    if spec.element == "py.Complex":
        return "complex"
    return spec.element


def _os_error(tag: str, message: str, path: str) -> tuple[str, str, dict]:
    numbers = {
        "NotFound": errno.ENOENT,
        "Denied": errno.EACCES,
        "NotPermitted": errno.EPERM,
        "Exists": errno.EEXIST,
        "NotDir": errno.ENOTDIR,
        "IsDir": errno.EISDIR,
        "Invalid": errno.EINVAL,
        "NotEmpty": errno.ENOTEMPTY,
        "TimedOut": errno.ETIMEDOUT,
        "BrokenPipe": errno.EPIPE,
        "WouldBlock": errno.EAGAIN,
    }
    if tag == "UnexpectedEof":
        expected = OSError(f"{message}: {path}" if path else message)
    else:
        number = numbers[tag] if tag in numbers else int(tag)
        expected = OSError(number, message, path) if path else OSError(number, message)
    attributes = {key: getattr(expected, key) for key in ("errno", "filename", "strerror")}
    return type(expected).__name__, str(expected), attributes


def _detail(ty: str, data: Any) -> Any:
    if ty in FLOATS and data is not None:
        return from_bits(int(data[0]) if isinstance(data, list) else data, ty)
    return data


def _exception(b: Binding, outcome: list[str]) -> tuple[str, str, dict]:
    _, symbol, tag, message, *fields = outcome
    raw = [json.loads(v) for v in fields]
    fn = b.fn
    if symbol == "py.Error":
        return tag, message, {}
    if e := b.failures[symbol].exception:
        name = fn.error or e.name
        attrs = {}
        if e.variants:
            v = next(v for v in e.variants if v.name == tag)
            label = v.alias if b.rich else v.name
            if b.rich and not fn.error:
                name += "." + label
                attrs = {f.name: _detail(f.ty, raw[int(f.source)]) for f in v.details}
            if "message" in v.fields and v.args[v.fields.index("message")] == "str":
                message = raw[v.fields.index("message")]
            elif v.args == ["str"]:
                message = raw[0]
            else:
                values = [
                    (
                        "..."
                        if ty not in SCALARS
                        else value[1]
                        if ty in FLOATS
                        else str(value).lower()
                        if ty == "bool"
                        else str(value)
                    )
                    for ty, value in zip(v.args, raw, strict=True)
                ]
                message = label + ("(" + ", ".join(values) + ")" if values else "")
        else:
            if not e.message and not fn.show_error:
                message = e.name if b.returns_result else f"{fn.name} failed"
            if b.rich and not fn.error:
                attrs = {d.name: _detail(d.ty, x) for d, x in zip(e.details, raw, strict=True)}
        return name, message, attrs
    standard = {
        "std.Overflow": ("OverflowError", "arithmetic overflow"),
        "std.DivByZero": ("ZeroDivisionError", "division by zero"),
        "std.NotFound": ("LookupError", "not found"),
        "std.json.Bad": ("ValueError", message),
        "std.Malformed": ("ValueError", f"malformed input at byte {raw[0] if raw else 0}"),
    }
    if b.rich and symbol in ("std.sys.IoError", "std.os.Errno"):
        if fn.error:
            return fn.error, message, {}
        return _os_error(tag, message, raw[0] if raw else "")
    if b.rich and symbol in standard:
        kind, detail = standard[symbol]
        return fn.error or kind, message if fn.show_error else detail, {}
    if symbol == "()" and b.returns_result:
        message = "operation failed"
    if not b.returns_result and not fn.show_error:
        message = f"{fn.name} failed"
    return fn.error or "RuntimeError", message, {}


def compare(b: Binding, expected: dict, got: dict, module: str | None) -> str | None:
    if "problem" in got:
        return str(got["problem"])
    err = got.get("error", {})
    if "trap" in expected:
        code = expected["trap"]
        kind = next(
            (
                target
                for trap, target in {
                    "integer_overflow": "OverflowError",
                    "division_by_zero": "ZeroDivisionError",
                    "bounds_check": "IndexError",
                    "assertion_failed": "AssertionError",
                }.items()
                if trap in code
            ),
            "RuntimeError",
        )
        if err.get("name") != kind:
            return f"Blood trapped ({code}), expected {kind}, got {got!r}"
        return None
    reply = expected["reply"]
    changed = [p for p in b.args if p.mode == "mut"]
    if changed:
        mutated, reply = reply[-len(changed) :], reply[: -len(changed)]
        if got.get("discarded_output") and reply[0] == "error" and b.fn.output_like >= 0:
            # Omitted out= is internal to the adapter. A failure discards
            # it, so compare all and only the buffers the caller can see.
            changed, mutated = changed[:-1], mutated[:-1]
        if len(got["mutations"]) != len(mutated):
            return "incorrect number of writable buffers"
        for p, raw, after in zip(changed, mutated, got["mutations"], strict=True):
            if not _equal(p, json.loads(raw), after):
                return f"writable buffer {p.name} differs from the direct Blood call"
    if reply[0] == "error":
        name, message, attrs = _exception(b, reply)
        exc = b.failures[reply[1]].exception
        if name != err.get("name"):
            return f"expected {name}, got {err.get('name', 'a return value')}"
        if (
            exc
            and not b.fn.error
            and (exc.base not in err["bases"] or (module and err["module"] != module))
        ):
            qualified = f"{module}.{name}" if module else name
            return f"expected {qualified} derived from {exc.base}, got {err!r}"
        if name == "KeyError" or (exc and not b.fn.error and exc.base == "KeyError"):
            message = str(KeyError(message))
        if message != err.get("message"):
            return f"expected {name}({message!r}), got {err.get('message')!r}"
        for field, value in attrs.items():
            actual = err["attrs"].get(field, "<missing>")
            if isinstance(actual, dict) and "float64" in actual:
                actual = from_bits(actual["float64"], "f64")
            if field not in err["attrs"] or not _same(value, actual):
                return f"{name}.{field} expected {value!r}, got {actual!r}"
        return None
    value = json.loads(reply[1])
    if (
        b.fn.kind == "method"
        and b.fn.name == "__next__"
        and b.result.kind == "option"
        and not b.returns_result
        and value is None
    ):
        if err.get("name") != "StopIteration":
            return f"expected StopIteration, got {err.get('name', 'a return value')}"
        return None
    if b.result.kind == "array":
        value = list(map(json.loads, value))
        shape, items = value
        if math.prod(shape) != len(items):
            return (
                f"Blood returned an invalid py.Array. Shape {shape} requires {math.prod(shape)} "
                f"elements but received {len(items)}. Use py.Array.new to validate the shape."
            )
    if err:
        return f"unexpected {err['name']}({err['message']!r})"
    if b.result.kind == "array":
        ty = b.result.element
        dtype = {"bool": "b1", "py.Complex": "c16"}.get(ty) or ty[0] + str(int(ty[1:]) // 8)
        if got["dtype"] != dtype:
            return f"expected array dtype {dtype}, got {got['dtype']}"
    if _type(b.result, value) != got["type"]:
        return f"expected {_type(b.result, value)}, got {got['type']}"
    if not _equal(b.result, value, got["value"]):
        return f"expected {value!r} from Blood, got {got['value']!r}"
    return None

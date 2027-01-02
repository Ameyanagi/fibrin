"""Python-visible contracts derived from the same interface as the adapters."""

from __future__ import annotations

from collections.abc import Iterator

from .model import _ARRAY_DTYPES, Function, Module

_STANDARD = {
    "std.Malformed": "ValueError",
    "std.json.Bad": "ValueError",
    "std.NotFound": "LookupError",
    "std.Overflow": "OverflowError",
    "std.DivByZero": "ZeroDivisionError",
    "std.os.Errno": "OSError",
    "std.sys.IoError": "OSError",
}


def _results(m: Module, ty: int) -> Iterator[str]:
    item = m.types[ty]
    if item.failure:
        yield item.failure
    for child in item.children:
        yield from _results(m, child)


def _raises(m: Module, f: Function) -> Iterator[str]:
    if f.borrow:
        yield "TypeError\n    The argument type or buffer dtype does not match."
        yield "BufferError\n    A buffer has an incompatible layout or overlaps writable storage."
        if f.output_like >= 0:
            yield "ValueError\n    The output shape must match the input."
    for failure in [*f.failures, *_results(m, f.result)]:
        if failure == "py.Error":
            yield "BaseException\n    Propagates the exception raised by Python or the binding."
            continue
        mapped = next((e for e in m.exceptions if e.symbol == failure), None)
        if not mapped:
            default = _STANDARD.get(failure, "RuntimeError") if m.rich_errors else "RuntimeError"
            if default == "OSError" and not f.error:
                yield "OSError or a subclass\n    Inspect errno, strerror and filename when available."
            else:
                yield f.error or default
            continue
        name = f.error or mapped.name
        if name == mapped.name:
            name += f" ({mapped.base})"
        if m.rich_errors and mapped.details and not f.error:
            name += "\n    Attributes include " + ", ".join(d.name for d in mapped.details) + "."
        if m.rich_errors and mapped.variants and not f.error:
            for variant in mapped.variants:
                name += f"\n    {mapped.name}.{variant.alias}"
                if variant.details:
                    name += " with " + ", ".join(d.name for d in variant.details)
        yield name


def _parameters(m: Module, f: Function) -> Iterator[str]:
    for i, arg in enumerate(f.args):
        item = m.types[arg.ty]
        if arg.view:
            rank = "any rank" if arg.layout else "one-dimensional"
            access = "writable" if arg.mode == "mut" else "read-only access"
            order = "strided" if arg.layout == "view" else "C-contiguous"
            info = f"{_ARRAY_DTYPES[arg.view]} buffer, {rank}, {order}, {access}"
            info += "\n    Native byte order and aligned storage. Borrowed without copying."
            if f.output_like >= 0 and i == len(f.args) - 1:
                info += f"\n    Optional. Same shape as {f.args[f.output_like].name}. Omit to allocate a NumPy array."
            elif arg.mode == "mut":
                info += " Modified in place."
        elif item.kind == "py.Array":
            info = f"{_ARRAY_DTYPES[m.types[item.children[0]].blood]} buffer, copied in C order"
        elif item.kind == "py.Buffer":
            info = "buffer"
        else:
            info = item.hint.replace("_abc.", "").replace("_pathlib.", "")
            if item.blood in _ARRAY_DTYPES and info != "bool":
                info += f" ({_ARRAY_DTYPES[item.blood]})"
        yield f"{arg.name}  {info}"


def describe(m: Module) -> None:
    """Keep authored prose and CPython text signatures intact."""
    for f in m.functions:
        if f.kind in {"const", "init", "set", "write_field", "record"}:
            continue
        if f.kind == "method" and f.name in ("__repr__", "__str__") and not f.failures:
            # A generic "Returns str" adds nothing to these built-in methods.
            continue
        if f.kind in {"get", "read_field"}:
            writable = any(
                g.owner == f.owner and g.name == f.name and g.kind in {"set", "write_field"}
                for g in m.functions
            )
            mode = "read/write" if writable else "read-only"
            f.doc = (f.doc + "\n\n" + f"{m.types[f.result].hint} ({mode})").strip()
            continue
        failures = list(dict.fromkeys(_raises(m, f)))
        buffers = f.borrow or any(m.types[p.ty].kind in {"py.Buffer", "py.Array"} for p in f.args)
        sections = [f.doc] if f.doc else []
        if (buffers or failures or not f.doc) and f.args and f.receiver != "record":
            sections.append("Parameters\n----------\n" + "\n".join(_parameters(m, f)))
        if (
            f.borrow
            and sum(bool(p.view) for p in f.args) > 1
            and any(p.mode == "mut" for p in f.args)
        ):
            sections.append("Writable storage must not overlap another argument.")
        if f.output_like >= 0:
            sections.append("Returns\n-------\nThe supplied out object or a new NumPy array.")
        elif f.kind in ("function", "method", "static", "classmethod") and (
            buffers or failures or not f.doc
        ):
            hint = (
                m.types[f.result].hint.replace("_npt.", "numpy.typing.").replace("_np.", "numpy.")
            )
            sections.append("Returns\n-------\n" + hint)
        if failures:
            sections.append("Raises\n------\n" + "\n".join(failures))
        f.doc = "\n\n".join(sections)

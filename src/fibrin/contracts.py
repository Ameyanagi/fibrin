"""A path-independent view of the Python surface, built without loading user code."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from .compiler import Build, build_dir
from .descriptions import _STANDARD, _results
from .errors import FibrinError
from .model import _ARRAY_DTYPES, ErrorDetail, Function, Module, Param, dispatch_arg
from .project import Project
from .verification.cases import check_bounds
from .verification.plan import binding_for, machine_for

SCHEMA = "fibrin.api/v1"
KINDS = {
    "normal": "positional-or-keyword",
    "kw": "keyword-only",
    "pos": "positional-only",
    "args": "var-positional",
    "kwargs": "var-keyword",
}


def _class_name(m: Module, owner: int) -> str:
    cls = m.classes[owner]
    return f"{m.classes[cls.parent].name}.{cls.name}" if cls.parent >= 0 else cls.name


def _hint(m: Module, index: int, *, argument: bool = False) -> str:
    t = m.types[index]
    if t.kind == "Result":
        return _hint(m, t.children[0])
    if t.kind == "Option":
        return _hint(m, t.children[0], argument=argument) + " | None"
    if argument:
        if t.kind in ("bytes", "std.bytes.Bytes", "py.Array", "py.Buffer"):
            return "Buffer"
        if t.kind == "std.path.OsPath":
            return "str | bytes | PathLike[str] | PathLike[bytes]"
        if t.kind in ("Vec", "Map", "Set", "tuple"):
            ctor = {"Map": "Mapping", "tuple": "tuple"}.get(t.kind, "Iterable")
            return ctor + "[" + ", ".join(_hint(m, i, argument=True) for i in t.children) + "]"
    return (
        t.hint.replace("_npt.", "numpy.typing.")
        .replace("_np.", "numpy.")
        .replace("_pathlib.", "pathlib.")
        .replace("_datetime.", "datetime.")
        .replace("_uuid.", "uuid.")
    )


def _value(m: Module, index: int, *, argument: bool = False) -> dict:
    item = m.types[index]
    if item.kind == "Result":
        return _value(m, item.children[0])
    result: dict = {"type": _hint(m, index, argument=argument), "native": item.blood}
    if item.kind == "py.Array":
        result["buffer"] = {
            "dtype": _ARRAY_DTYPES[m.types[item.children[0]].blood],
            "storage": "copy" if argument else "allocate",
            "writable": False,
            "layout": "strided" if argument else "C",
            "aligned": not argument,
            "native_endian": not argument,
            "shape": None,
        }
    return result


def _parameter(m: Module, p: Param, fn: Function) -> dict:
    spec = _value(m, p.ty, argument=True)
    if p.kind in ("args", "kwargs"):
        children = m.types[p.ty].children
        spec["type"] = _hint(m, children[-1], argument=True) if children else "Any"
    if p.view:
        shape = [dim if dim >= 0 else None for dim in p.shape] or (None if p.layout else [None])
        spec = {
            "type": "Buffer",
            "native": f"[{p.view}]",
            "buffer": {
                "dtype": _ARRAY_DTYPES[p.view],
                "storage": "borrow",
                "writable": p.mode == "mut",
                "aligned": True,
                "native_endian": True,
                "layout": "strided" if p.layout == "view" else "C",
                "shape": shape,
            },
        }
        if fn.output_like >= 0 and p.name == "out":
            spec["buffer"]["like"] = fn.args[fn.output_like].name
            spec["type"] = "Buffer | None"
    return {
        "name": p.name,
        "kind": KINDS[p.kind],
        **spec,
        "required": not p.fallback and p.kind not in ("args", "kwargs"),
        # Use the same spelling as the stub, preserving e.g. False vs 0.
        "default": p.display or None,
    }


def _raises(m: Module, fn: Function) -> list[str]:
    result = set()
    if fn.kind == "method" and fn.name == "__next__" and m.types[fn.result].kind == "Option":
        result.add("StopIteration")
    for name in [*fn.failures, *_results(m, fn.result)]:
        error = next((e for e in m.exceptions if e.symbol == name), None)
        if name == "py.Error":
            result.add("BaseException")
        elif fn.error:
            result.add(fn.error)
        elif error:
            result.add(error.name)
        else:
            result.add(_STANDARD.get(name, "RuntimeError") if m.rich_errors else "RuntimeError")
    return sorted(result)


def _signature(m: Module, fn: Function) -> dict:
    params = [_parameter(m, p, fn) for p in fn.args]
    kind = "constructor" if fn.kind == "record" else fn.kind
    result = _value(m, fn.result)
    if kind == "constructor":
        result = {"type": _class_name(m, fn.owner)}
    elif fn.receiver == "record" and fn.name == "__replace__":
        result = {"type": "Self"}
    elif fn.receiver == "record" and fn.name == "__getnewargs_ex__":
        result = {"type": "tuple[tuple[()], dict[str, Any]]"}
    elif fn.inplace and m.types[fn.result].kind == "()":
        result = {"type": "Self"}
    elif fn.output_like >= 0:
        dtype = _ARRAY_DTYPES[fn.args[-1].view]
        result = {
            "type": f"numpy.typing.NDArray[numpy.{dtype}] | supplied buffer",
            "out_identity": True,
            "shape_like": fn.args[fn.output_like].name,
            "allocated_dtype": dtype,
        }
    elif kind == "method" and fn.name == "__next__" and m.types[fn.result].kind == "Option":
        result = _value(m, m.types[fn.result].children[0])
    return {
        "kind": kind,
        "parameters": params,
        "returns": result,
        "raises": _raises(m, fn),
        "async": fn.asyncio,
        "nogil": fn.nogil,
        "mutates_receiver": fn.receiver == "mut",
        "dispatch": _ARRAY_DTYPES[dispatch_arg(fn).view] if fn.overload else None,
    }


def _exception(base: str, fields: list[ErrorDetail]) -> dict:
    return {
        "base": base,
        "fields": {
            d.name: {
                "type": d.ty
                if d.ty in ("str", "bool")
                else "float"
                if d.ty.startswith("f")
                else "int",
                "native": d.ty,
                "optional": d.optional,
            }
            for d in fields
        },
    }


def _coverage(build: Build, m: Module) -> dict:
    settings = {c.name: c for c in build.project.verify}
    result = {}
    names = set()
    for fn in m.functions:
        if fn.kind != "function" or fn.owner >= 0:
            continue
        name = fn.name
        names.add(name)
        label = name + (f"[{_ARRAY_DTYPES[dispatch_arg(fn).view]}]" if fn.overload else "")
        config = settings.get(name)
        try:
            binding = binding_for(build, m, fn)
            entry = {"mode": "direct", "requires_numpy": binding.uses_numpy}
            if config:
                if config.methods or config.steps:
                    raise ValueError("methods and steps require a class")
                check_bounds(binding, config)
                if not config.source(build.project.root).is_file():
                    raise ValueError("missing Python reference")
                entry.update(
                    mode="reference",
                    reference=config.reference,
                    bounds={k: list(v) for k, v in config.bounds.items()},
                )
        except (ValueError, FibrinError) as exc:
            entry = {"mode": "skipped", "reason": str(exc)}
        result[label] = entry
    for owner, cls in enumerate(m.classes):
        if cls.parent >= 0:
            continue
        names.add(cls.name)
        config = settings.get(cls.name)
        try:
            state = machine_for(build, m, owner, config)
            if not config:
                raise ValueError(f"opt in with --binding {cls.name}")
            if config.reference and not config.source(build.project.root).is_file():
                raise ValueError("missing Python reference")
            result[cls.name] = {
                "mode": "stateful",
                "methods": [b.fn.name for b in state.methods],
                "steps": state.steps,
                "reference": state.reference or None,
                "fields": [field.name for field in state.fields],
            }
        except ValueError as exc:
            result[cls.name] = {"mode": "skipped", "reason": str(exc)}
    if unknown := settings.keys() - names:
        raise FibrinError(f"unknown verification target {min(unknown)!r}")
    return result


def _costs(m: Module, name: str, fn: Function) -> list[dict]:
    notes: list[dict] = []

    def note(code: str, message: str) -> None:
        notes.append({"code": code, "target": name, "message": message})

    if fn.receiver == "mut" and fn.owner >= 0 and m.classes[fn.owner].shared:
        if fn.kind != "write_field":
            note(
                "snapshot",
                "Clones the receiver before mutation. Separate large read-only data from frequently updated fields.",
            )
        elif len(m.classes[fn.owner].members) > 1:
            note(
                "field-update",
                "Replaces one field and clones the remaining fields. Large owned values may be copied.",
            )
    for p in fn.args:
        if p.view:
            continue
        t = m.types[p.ty]
        if t.kind == "py.Array":
            note(
                "array-copy",
                f"{p.name} is copied into C-order storage. Consider a borrowed slice or py.View for read-only access.",
            )
        elif t.kind in ("Vec", "Set", "Map", "bytes", "std.bytes.Bytes"):
            note(
                "conversion",
                f"{p.name} is converted into owned {t.blood} storage. Batch repeated calls or borrow compatible buffers.",
            )
    out = m.types[fn.result]
    if out.kind == "Result":
        out = m.types[out.children[0]]
    if fn.output_like >= 0:
        note(
            "optional-allocation",
            "Omitting out allocates an array. Pass out= to reuse a compatible destination.",
        )
    elif out.kind == "py.Array":
        note(
            "array-result",
            "The result allocates an independent NumPy array. Consider out= for repeated operations.",
        )
    elif out.kind in ("Vec", "Set", "Map"):
        note(
            "collection-result",
            f"Returning {out.blood} builds a Python collection and converts its elements.",
        )
    return notes


def contract(build: Build, m: Module) -> dict:
    """Resolve every public type and owner, omitting internal indices and paths."""
    functions: dict[str, list[dict]] = defaultdict(list)
    classes: dict[str, dict] = {}
    exceptions = {}
    constants = {}
    diagnostics = []
    review = []
    for owner, cls in enumerate(m.classes):
        name = _class_name(m, owner)
        classes[name] = {
            "kind": cls.kind,
            "members": cls.aliases,
            "subclassable": cls.subclass,
            "frozen": cls.frozen,
            "dynamic": cls.dynamic,
            "record": cls.record,
            "ordered": cls.order,
            "fields": {},
        }
        if cls.dynamic:
            review.append(f"{name} admits dynamic instance attributes")
    for e in m.exceptions:
        exceptions[e.name] = _exception(e.base, e.details)
        if m.rich_errors:
            for v in e.variants:
                exceptions[f"{e.name}.{v.alias}"] = _exception(e.name, v.details)
    for fn in m.functions:
        parent = _class_name(m, fn.owner) if fn.owner >= 0 else ""
        name = f"{parent}.{fn.name}" if parent else fn.name
        if fn.kind == "init":
            review.append("Module initialization can create or replace Python attributes")
            continue
        diagnostics.extend(_costs(m, name, fn))
        if fn.kind == "const":
            constants[name] = _value(m, fn.result)
            review.append(f"{name} has a runtime constant value")
        elif fn.kind in ("read_field", "get", "write_field", "set"):
            prop = classes[parent]["fields"].setdefault(name.split(".")[-1], {"writable": False})
            if fn.kind in ("read_field", "get"):
                prop.update(_value(m, fn.result), raises=_raises(m, fn))
            else:
                prop.update(
                    writable=True,
                    accepts=_value(m, fn.args[0].ty, argument=True),
                    setter_raises=_raises(m, fn),
                )
        else:
            sig = _signature(m, fn)
            functions[name].append(sig)
            if any(p["default"] == "..." for p in sig["parameters"]):
                review.append(f"{name} uses a default expression evaluated by Blood")
    for variants in functions.values():
        variants.sort(key=lambda s: s["dispatch"] or "")
    if any(p.suffix == ".py" for p in build.project.python_files):
        review.append("Handwritten Python modules may change or re-export the native API")
    if any(p.suffix == ".pyi" for p in build.project.python_files):
        review.append("Handwritten stubs can override generated type hints")
    return {
        "schema": SCHEMA,
        "module": m.name,
        "version": m.version,
        "functions": dict(functions),
        "classes": classes,
        "exceptions": exceptions,
        "constants": constants,
        "verification": _coverage(build, m),
        "diagnostics": [dict(row) for row in sorted({tuple(n.items()) for n in diagnostics})],
        "review": sorted(set(review)),
    }


def inspect_project(path: Path, offline: bool = False) -> dict:
    with build_dir(Project.load(path), offline=offline, release=False) as build:
        spec = build.generate()
        build.blood("check", quiet=True)
        return contract(build, spec)


def _display_type(spec: dict) -> str:
    if buffer := spec.get("buffer"):
        dims = buffer["shape"]
        shape = ""
        if "like" in buffer:
            shape = f"[like {buffer['like']}]"
        elif dims is not None:
            shape = "[" + ", ".join("*" if d is None else str(d) for d in dims) + "]"
        layout = "C-contiguous" if buffer["layout"] == "C" else "strided"
        access = "writable" if buffer["writable"] else "read"
        mode = {"borrow": f"{access}, borrowed", "copy": "copied", "allocate": "new array"}
        return f"{buffer['dtype']}{shape} ({layout}, {mode[buffer['storage']]})"
    if spec.get("out_identity"):
        return f"{spec['allocated_dtype']} like {spec['shape_like']} or the supplied out"
    if spec.get("native") in _ARRAY_DTYPES and spec["type"] not in {"bool", "str"}:
        return f"{spec['type']} ({spec['native']})"
    return str(spec["type"])


def _display_function(name: str, signature: dict) -> str:
    params = signature["parameters"]
    rendered = []
    star = False
    for i, param in enumerate(params):
        kind = param["kind"]
        if kind == "keyword-only" and not star:
            rendered.append("*")
            star = True
        if kind == "var-positional":
            star = True
        prefix = {"var-positional": "*", "var-keyword": "**"}.get(kind, "")
        text = f"{prefix}{param['name']}: {_display_type(param)}"
        if param["default"] is not None:
            text += "=" + param["default"]
        rendered.append(text)
        if kind == "positional-only" and (i + 1 == len(params) or params[i + 1]["kind"] != kind):
            rendered.append("/")
    modifiers = "async " if signature["async"] else ""
    if signature["kind"] == "constructor":
        name = name.removesuffix(".__init__")
    if signature["mutates_receiver"]:
        modifiers += "mut "
    result = f"{modifiers}{name}({', '.join(rendered)}) -> {_display_type(signature['returns'])}"
    if signature["nogil"]:
        result += "  [nogil]"
    if signature["raises"]:
        result += "  raises " + ", ".join(signature["raises"])
    return result


def render(data: dict) -> str:
    lines = [f"{data['module']} {data['version']}", "", "Python API"]
    for name, entry in sorted(data["classes"].items()):
        details = [
            f"{key}: {_display_type(value)}" + ("" if value["writable"] else " (read-only)")
            for key, value in entry["fields"].items()
        ]
        lines.append(f"  {entry['kind']} {name}")
        if details:
            lines.append(f"    fields  {', '.join(details)}")
        if entry["members"]:
            lines.append(f"    members  {', '.join(entry['members'])}")
    for name, variants in sorted(data["functions"].items()):
        for sig in variants:
            lines.append("  " + _display_function(name, sig))
    for name, value in sorted(data["constants"].items()):
        lines.append(f"  {name}: {_display_type(value)}")
    for name, error in sorted(data["exceptions"].items()):
        fields = ", ".join(
            f"{k}: {_display_type(v)}" + (" | None" if v["optional"] else "")
            for k, v in error["fields"].items()
        )
        lines.append(f"  {name}({error['base']})" + (f"  fields {fields}" if fields else ""))
    lines.extend(["", "Verification plan"])
    for name, coverage in sorted(data["verification"].items()):
        mode = coverage["mode"]
        text = {
            "direct": "direct Blood vs wheel",
            "reference": "direct Blood, wheel and Python",
            "stateful": "stateful",
            "skipped": "skipped",
        }[mode]
        if mode == "skipped":
            text += f" ({coverage['reason']})"
        if mode == "stateful":
            text += f" ({coverage['steps']} steps using {', '.join(coverage['methods'])})"
        if coverage.get("reference"):
            text += f"  {coverage['reference']}"
        if coverage.get("requires_numpy"):
            text += "  [requires NumPy]"
        lines.append(f"  {name}  {text}")
    if data["diagnostics"]:
        lines.extend(["", "Performance"])
        lines.extend(f"  {d['target']}  {d['message']}" for d in data["diagnostics"])
    if data["review"]:
        lines.extend(["", "Check by hand", *("  " + label for label in data["review"])])
    return "\n".join(lines)

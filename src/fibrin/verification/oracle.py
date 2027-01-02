"""Emit a temporary Blood reference library, independent of the Python adapter."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from ..compiler import Build
from ..errors import FibrinError
from ..model import ErrorVariant
from .plan import FLOATS, SCALARS, Binding, Value


def _encoded(value: Value, expr: str) -> str:
    if value.element == "()":
        return '"null"'
    if value.kind == "array":
        items = _encoded(Value("vector", value.element), expr + ".values")
        return f"array_response(std.json.encode({expr}.shape), {items})"
    if value.element in FLOATS:
        if value.kind in ("slice", "vector"):
            return f"bits{value.element[1:]}({expr})"
        if value.kind == "scalar":
            return f"std.json.encode({expr}.to_bits())"
        if value.kind == "option":
            return f'match {expr} {{ .Some(v) => std.json.encode(v.to_bits()), .None => "null" }}'
    return f"std.json.encode({expr})"


def _variant(v: ErrorVariant) -> str:
    params, values = [], []
    for i, ty in enumerate(v.args):
        name = f"field{i}"
        capture = ty in SCALARS or any(d.source == str(i) for d in v.details)
        prefix = f"r#{v.fields[i]}: " if v.fields else ""
        params.append(prefix + (name if capture else "_"))
        # A separate vector preserves the original order, including hidden fields.
        values.append(f"std.json.encode({name})" if capture else '"null"')
    pattern = f".r#{v.name}"
    if params:
        left, right = (" { ", " }") if v.fields else ("(", ")")
        pattern += left + ", ".join(params) + right
    return (
        f'{pattern} => ["error", "{v.name}", ""]'
        if not values
        else f'{pattern} => ["error", "{v.name}", "", {", ".join(values)}]'
    )


def _error(b: Binding) -> str:
    """Record the original Blood tag, message and public fields, never a Python class."""
    e = b.exception
    if e and e.variants:
        return "match err { " + ", ".join(_variant(v) for v in e.variants) + " }"
    if b.failure == "py.Error":
        return '["error", err.kind.clone(), err.message.clone()]'
    message = '""'
    details = []
    if e:
        if e.message:
            message = "err.message.clone()"
        details = [f"std.json.encode(err.r#{d.source})" for d in e.details]
    elif b.failure == "std.Malformed":
        details = ["std.json.encode(err.at)"]
    elif b.failure == "std.json.Bad":
        message = "err.format()"
    elif b.failure == "str":
        message = "err.clone()"
    if b.fn.show_error or (b.returns_result and not e and not b.rich and b.failure != "()"):
        message = '"$err"'
    return "[" + ", ".join(['"error"', '""', message, *details]) + "]"


def _adapter(b: Binding, index: int) -> str:
    fields = ["omit: bool"]
    prepare: list[str] = []
    args: list[str] = []
    post: list[str] = []
    default = None
    for i, p in enumerate(b.args):
        n = f"a{i}"
        ty = p.element
        var = f"c.{n}"
        if p.kind in ("vector", "bytes", "array", "slice"):
            ty = f"Vec<{ty}>"
        elif p.kind == "option":
            ty = f"Option<{ty}>"
        if p.kind == "array" or p.layout in ("layout", "view"):
            fields.append(f"s{i}: Vec<u64>")
        if p.kind == "array":
            var = f"py.Array<{p.element}> {{ shape: c.s{i}, values: {var} }}"
        if p.layout in ("layout", "view"):
            fields.extend([f"t{i}: Vec<i64>", f"o{i}: u64", f"z{i}: u64"])
            prepare.append(
                f"let layout{i} = py.Layout {{ shape: c.s{i}, strides: c.t{i}, origin: c.o{i}, itemsize: c.z{i} }}"
            )
        if p.layout == "view":
            var = f"py.View.new<{p.element}>({var}, move layout{i})"
        fields.append(f"{n}: {ty}")
        prepare.append(f"let {n} = {var}")
        if p.default and default is None:
            default = len(args)
        args.append(("mut " if p.mode == "mut" else "move " if p.mode == "move" else "") + n)
        if p.layout == "layout":
            args.append(f"layout{i}")
        if p.mode == "mut":
            post.append(f"answer.push({_encoded(p, n)})")

    def invoke(arguments: list[str]) -> str:
        call = f"{b.fn.symbol}({', '.join(arguments)})"
        if b.failure:
            if not b.returns_result:
                call = "try " + call
            value = _encoded(b.result, "value")
            capture = "_" if b.result.element == "()" else "value"
            return f'match {call} {{ .Ok({capture}) => ["ok", {value}], .Err(err) => {_error(b)} }}'
        if b.result.element == "()":
            return f'{{ {call}; ["ok", "null"] }}'
        return f'{{ let value = {call}; ["ok", {_encoded(b.result, "value")}] }}'

    expression = invoke(args)
    if default is not None:
        expression = f"if c.omit {{ {invoke(args[:default])} }} else {{ {expression} }}"
    body = "\n    ".join([*prepare, f"let answer: Vec<str> = {expression}", *post])
    return f"""
@derive(std.Json)
priv struct Input{index} {{ {", ".join(fields)} }}

@export("fb_case_{index}")
pub fn case_{index}(raw: [u8], mut output: [u8]) -> u64 {{
    let text = std.text.from_utf8_slice(raw) catch {{ _ => return 0 }}
    let c = std.json.decode<Input{index}>(text) catch {{ _ => return 0 }}
    {body}
    write_response(std.json.encode(answer), mut output)
}}
"""


def compile_oracle(build: Build, bindings: list[Binding]) -> Path:
    # Compile only after the actual wheel is sealed. The only shared inputs
    # are the original sources, runtime types, and the selected toolchain.
    source = Path(__file__).with_name("oracle.blood").read_text(encoding="utf-8")
    source += "".join(_adapter(b, i) for i, b in enumerate(bindings))
    driver = build.source / "fibrin_reference.blood"
    if driver.exists():
        raise FibrinError("rename fibrin_reference.blood before running binding verification")
    adapter = build.source / "fibrin_bindings.blood"
    parked = build.work / "saved_bindings.blood"
    suffix = {"darwin": ".dylib", "win32": ".dll"}.get(sys.platform, ".so")
    output = build.work / ("reference" + suffix)
    os.replace(adapter, parked)
    try:
        driver.write_text(source, encoding="utf-8")
        build.blood(
            "build",
            "--emit",
            "cdylib",
            "--rt-prefix",
            "fboracle",
            "--release" if build.release else "--dev",
            "-o",
            str(output),
        )
    finally:
        driver.unlink(missing_ok=True)
        os.replace(parked, adapter)
    return output

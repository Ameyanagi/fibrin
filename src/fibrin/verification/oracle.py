"""Emit a temporary Blood reference library, independent of the Python adapter."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from ..compiler import Build
from ..errors import FibrinError
from ..model import ErrorVariant
from .plan import FLOATS, SCALARS, Binding, Failure, StateMachine, Value


def _encoded(value: Value, expr: str) -> str:
    if value.element == "()":
        return '"null"'
    if value.kind == "array":
        items = _encoded(Value("vector", value.element), expr + ".values")
        return f"encoded_pair(std.json.encode({expr}.shape), {items})"
    if value.element == "py.Complex":
        if value.kind in ("slice", "vector"):
            return f"complex_vector_bits({expr})"
        if value.kind == "option":
            return (
                f'match {expr} {{ .Some(v) => std.json.encode(complex_bits(v)), .None => "null" }}'
            )
        return f"std.json.encode(complex_bits({expr}))"
    if value.element in FLOATS:
        if value.kind in ("slice", "vector"):
            return f"bits{value.element[1:]}({expr})"
        if value.kind == "scalar":
            return f"std.json.encode({expr}.to_bits())"
        if value.kind == "option":
            return f'match {expr} {{ .Some(v) => std.json.encode(v.to_bits()), .None => "null" }}'
    return f"std.json.encode({expr})"


def _variant(symbol: str, v: ErrorVariant) -> str:
    params, values = [], []
    for i, ty in enumerate(v.args):
        name = f"field{i}"
        detail = next((d for d in v.details if d.source == str(i)), None)
        capture = ty in SCALARS or detail is not None
        prefix = f"r#{v.fields[i]}: " if v.fields else ""
        params.append(prefix + (name if capture else "_"))
        # A separate vector preserves the original order, including hidden fields.
        if ty in FLOATS:
            # Blood formats a float for the enum's message but the public
            # attribute carries its exact value, including f32 rounding.
            values.append(f'encoded_pair(std.json.encode({name}.to_bits()), "${name}")')
        elif detail and detail.optional and detail.ty in FLOATS:
            values.append(_encoded(Value("option", detail.ty), name))
        else:
            values.append(f"std.json.encode({name})" if capture else '"null"')
    pattern = f".r#{v.name}"
    if params:
        left, right = (" { ", " }") if v.fields else ("(", ")")
        pattern += left + ", ".join(params) + right
    fields = "".join(", " + value for value in values)
    return f'{pattern} => ["error", "{symbol}", "{v.name}", ""{fields}]'


def _error(b: Binding, failure: Failure) -> str:
    """Record the original Blood tag, message and public fields, never a Python class."""
    e, ty = failure.exception, failure.symbol
    if e and e.variants:
        return "match err { " + ", ".join(_variant(ty, v) for v in e.variants) + " }"
    if ty == "py.Error":
        return '["error", "py.Error", err.kind.clone(), err.message.clone()]'
    if b.rich and not b.fn.error:
        if ty == "std.sys.IoError":
            return (
                '["error", "std.sys.IoError", io_tag(err.kind), err.kind.message(), '
                "std.json.encode(err.path)]"
            )
        if ty == "std.os.Errno":
            return '["error", "std.os.Errno", "${err.code}", err.message()]'
    message = '""'
    details = []
    if e:
        if e.message:
            message = "err.message.clone()"
        details = [
            _encoded(Value("option" if d.optional else "scalar", d.ty), f"err.r#{d.source}")
            for d in e.details
        ]
    elif ty == "std.Malformed":
        details = ["std.json.encode(err.at)"]
    elif ty == "std.json.Bad":
        message = "err.format()"
    elif ty == "std.sys.IoError" and b.rich:
        message = '"$err"'
    elif ty == "std.os.Errno" and b.rich:
        message = "err.message()"
    elif ty == "str":
        message = "err.clone()"
    if b.fn.show_error or (b.returns_result and not e and not b.rich and ty != "()"):
        message = '"$err"'
    return "[" + ", ".join(['"error"', f'"{ty}"', '""', message, *details]) + "]"


def _mixed(b: Binding, call: str) -> str:
    """Catch each concrete failure without using the extension's exception adapters."""
    arms = []
    for failure in b.failures.values():
        shape = failure.shape
        assert shape is not None
        symbol = failure.symbol
        if not symbol.startswith("std."):
            symbol = b.fn.symbol.rsplit(".", 2 if b.fn.owner >= 0 else 1)[0] + ".r#" + symbol
        patterns = [(symbol, shape.fields, True)]
        if shape.variants:
            patterns = [(symbol + ".r#" + v.name, v.members, v.named) for v in shape.variants]
        for name, fields, named in patterns:
            parts = ", ".join(
                (f"r#{field}: " if named else "") + f"field{i}" for i, field in enumerate(fields)
            )
            pattern = name + (" { " + parts + " }" if named else f"({parts})" if parts else "")
            arms.append(
                f"{pattern} => {{ let err = {pattern}; fail Captured {{ data: {_error(b, failure)} }} }}"
            )
    return "try { " + call + " catch { " + ", ".join(arms) + " } }"


def _operation(b: Binding, machine: StateMachine | None = None) -> tuple[str, str, str, str]:
    fields = ["omit: bool"]
    prepare: list[str] = []
    args: list[str] = []
    post: list[str] = []
    default = None
    for i, p in enumerate(b.args):
        n = f"a{i}"
        ty = p.element
        var = f"c.{n}"
        if p.element == "py.Complex":
            ty = "ComplexBits"
            if p.kind == "scalar":
                var = f"from_complex_bits({var})"
            elif p.kind == "option":
                var = f"match {var} {{ .Some(v) => .Some(from_complex_bits(v)), .None => .None }}"
            else:
                var = f"complex_vector({var})"
        if p.element in FLOATS:
            ty = "u" + p.element[1:]
            if p.kind == "scalar":
                var = f"std.{p.element}.from_bits({var})"
            elif p.kind == "option":
                var = (
                    f"match {var} {{ .Some(v) => .Some(std.{p.element}.from_bits(v)), "
                    ".None => .None }"
                )
            else:
                var = f"floats{p.element[1:]}({var})"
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
        annotation = f": Option<{p.element}>" if p.kind == "option" else ""
        prepare.append(f"let {n}{annotation} = {var}")
        if p.default and default is None:
            default = len(args)
        args.append(("mut " if p.mode == "mut" else "move " if p.mode == "move" else "") + n)
        if p.layout == "layout":
            args.append(f"layout{i}")
        if p.mode == "mut":
            post.append(f"answer.push({_encoded(p, n)})")

    def invoke(arguments: list[str]) -> str:
        if b.fn.kind == "record":
            assert machine
            members = ", ".join(
                f"{field.symbol}: {arg}"
                for field, arg in zip(machine.fields, arguments, strict=True)
            )
            return f"{machine.symbol} {{ {members} }}"
        if b.fn.kind == "method":
            receiver = "mut instance" if b.fn.receiver == "mut" else "instance"
            arguments = [receiver, *arguments]
        call = f"{b.fn.symbol}({', '.join(arguments)})"
        if b.failures:
            if len(b.failures) > 1:
                call, failure = _mixed(b, call), "err.data"
            else:
                failure = _error(b, next(iter(b.failures.values())))
            if not b.returns_result and len(b.failures) == 1:
                call = "try " + call
            if b.fn.kind == "constructor":
                return (
                    f"match {call} {{ .Ok(value) => value, "
                    f".Err(err) => {{ let details: Vec<str> = {failure}; "
                    "return write_response(std.json.encode(details), mut output) } }"
                )
            value = _encoded(b.result, "value")
            capture = "_" if b.result.element == "()" else "value"
            return f'match {call} {{ .Ok({capture}) => ["ok", {value}], .Err(err) => {failure} }}'
        if b.fn.kind == "constructor":
            return call
        if b.result.element == "()":
            return f'{{ {call}; ["ok", "null"] }}'
        return f'{{ let value = {call}; ["ok", {_encoded(b.result, "value")}] }}'

    expression = invoke(args)
    if default is not None:
        expression = f"if c.omit {{ {invoke(args[:default])} }} else {{ {expression} }}"
    return ", ".join(fields), "\n    ".join(prepare), expression, "\n    ".join(post)


def _adapter(b: Binding, index: int) -> str:
    fields, prepare, expression, post = _operation(b)
    return f"""
@derive(std.Json)
priv struct Input{index} {{ {fields} }}

@export("fb_case_{index}")
pub fn case_{index}(raw: [u8], mut output: [u8]) -> u64 {{
    let text = std.text.from_utf8_slice(raw) catch {{ _ => return 0 }}
    let c = std.json.decode<Input{index}>(text) catch {{ _ => return 0 }}
    {prepare}
    let answer: Vec<str> = {expression}
    {post}
    write_response(std.json.encode(answer), mut output)
}}
"""


def _sequence(machine: StateMachine, index: int) -> str:
    """Replay the committed prefix in Blood. A trap never joins that prefix."""
    fields, prepare, constructor, _ = _operation(machine.constructor, machine)
    structs = []
    arms = []
    for number, method in enumerate(machine.methods):
        fields_m, prepare_m, operation, _ = _operation(method, machine)
        ty = f"Action{index}_{number}"
        structs.append(f"@derive(std.Json)\npriv struct {ty} {{ {fields_m} }}\n")
        arms.append(f"""
            {number} => {{
                let c = std.json.decode<{ty}>(step.data) catch {{ _ => return 0 }}
                {prepare_m}
                {operation}
            }},""")
    observe = "\n    ".join(
        f"answer.push({_encoded(field.value, 'instance.' + field.symbol)})"
        for field in machine.fields
    )
    return f"""
@derive(std.Json)
priv struct Constructor{index} {{ {fields} }}
@derive(std.Json)
priv struct Step{index} {{ tag: u64, data: str }}
@derive(std.Json)
priv struct Sequence{index} {{ initial: Constructor{index}, actions: Vec<Step{index}> }}
{"".join(structs)}
@export("fb_case_{index}")
pub fn case_{index}(raw: [u8], mut output: [u8]) -> u64 {{
    let text = std.text.from_utf8_slice(raw) catch {{ _ => return 0 }}
    let sequence = std.json.decode<Sequence{index}>(text) catch {{ _ => return 0 }}
    let instance = {{
        let c = sequence.initial
        {prepare}
        {constructor}
    }}
    let answer: Vec<str> = ["ok", "null"]
    for step in sequence.actions {{
        answer = match step.tag {{
            {"".join(arms)}
            _ => return 0,
        }}
    }}
    {observe}
    write_response(std.json.encode(answer), mut output)
}}
"""


def compile_oracle(build: Build, bindings: list[Binding], machines: list[StateMachine]) -> Path:
    # Compile only after the actual wheel is sealed. The only shared inputs
    # are the original sources, runtime types, and the selected toolchain.
    source = Path(__file__).with_name("oracle.blood").read_text(encoding="utf-8")
    source += "".join(_adapter(b, i) for i, b in enumerate(bindings))
    source += "".join(_sequence(m, i) for i, m in enumerate(machines, start=len(bindings)))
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

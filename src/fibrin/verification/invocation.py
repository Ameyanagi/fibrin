"""Call descriptions shared by individual functions and state sequences."""

from __future__ import annotations

import json
import reprlib
from collections.abc import Callable
from dataclasses import asdict

from ..model import _ARRAY_DTYPES
from . import cases
from .plan import FLOATS, Binding
from .process import Worker


def count(n: int, unit: str) -> str:
    return f"{n} {unit}" + ("" if n == 1 else "s")


def oracle_input(binding: Binding, data: dict) -> dict:
    raw = {"omit": data["omit"]}
    for i, p in enumerate(binding.args):
        keys = "a"
        if p.layout in ("layout", "view"):
            keys += "stoz"
        elif p.kind == "array":
            keys += "s"
        for prefix in keys:
            key = f"{prefix}{i}"
            raw[key] = data[key]
    return raw


def display_value(element: str, raw: object) -> object:
    if isinstance(raw, list):
        return [display_value(element, x) for x in raw]
    if element == "py.Complex" and isinstance(raw, dict):
        return complex(cases.from_bits(raw["real"], "f64"), cases.from_bits(raw["imag"], "f64"))
    if element in FLOATS and isinstance(raw, int):
        return cases.from_bits(raw, element)
    return raw


def call_text(binding: Binding, data: dict) -> str:
    args = []
    for i, p in enumerate(binding.args):
        if data["omit"] and (p.default or p.implicit_none):
            continue
        if binding.fn.output_like >= 0 and i == len(binding.args) - 1 and data["allocate"]:
            continue
        raw = data[f"a{i}"]
        value = reprlib.repr(bytes(raw) if p.kind == "bytes" else display_value(p.element, raw))
        if p.kind in {"slice", "array"}:
            # Show the dtype that actually selected an overload. The replay
            # also preserves exact layouts and storage flags for strided cases.
            dtype = f"np.{_ARRAY_DTYPES[p.element]}"
            shape = tuple(data[f"s{i}"])
            array = f"np.array({value}, dtype={dtype})"
            if p.layout == "view":
                offset = data[f"o{i}"] * data[f"z{i}"]
                strides = tuple(data[f"t{i}"])
                value = f"np.ndarray({shape}, {dtype}, buffer={array}, offset={offset}, strides={strides})"
            else:
                value = array if shape == (len(raw),) else f"{array}.reshape({shape})"
        args.append(value if binding.fn.args[i].kind == "pos" else p.name + "=" + value)
    return f"{binding.fn.name}({', '.join(args)})"


def _return_text(b: Binding, value: object) -> str:
    if b.result.kind == "array" and isinstance(value, list):
        shape, items = value
        return f"shape {shape} {reprlib.repr(display_value(b.result.element, items))}"
    return reprlib.repr(display_value(b.result.element, value))


def outcome(b: Binding, reply: dict) -> str:
    if "trap" in reply:
        return f"trap {reply['trap']}"
    if "problem" in reply:
        return str(reply["problem"])
    writable = [p for p in b.args if p.mode == "mut"]
    changes = reply.get("mutations", [])
    if "reply" in reply:
        raw = reply["reply"]
        if writable:
            changes = [json.loads(v) for v in raw[-len(writable) :]]
            raw = raw[: -len(writable)]
        if raw[0] == "error":
            text = " ".join(v for v in raw[1:] if v)
        else:
            value = json.loads(raw[1])
            if b.result.kind == "array":
                value = list(map(json.loads, value))
            text = _return_text(b, value)
    elif "error" in reply:
        err = reply["error"]
        text = f"{err['name']}({err['message']!r})" + (f" {err['attrs']}" if err["attrs"] else "")
    else:
        text = _return_text(b, reply["value"])
    for p, value in zip(writable, changes, strict=False):
        text += f"  {p.name}={reprlib.repr(display_value(p.element, value))}"
    return text


def wheel_options(binding: Binding) -> dict:
    fields: set[str] = set()
    for failure in binding.failures.values():
        if failure.symbol in ("std.sys.IoError", "std.os.Errno"):
            fields.update(("errno", "filename", "strerror"))
        if e := failure.exception:
            fields.update(d.name for d in e.details)
            for variant in e.variants:
                fields.update(d.name for d in variant.details)
    return {
        "mode": "call",
        "name": binding.fn.name,
        "args": [asdict(a) for a in binding.args],
        "result": asdict(binding.result),
        "output": len(binding.args) - 1 if binding.fn.output_like >= 0 else -1,
        "fields": sorted(fields),
    }


Issue = tuple[str, str]


def shrink(
    oracle: Worker, choices: list[int], issue: Issue, rerun: Callable[[list[int]], Issue | None]
) -> tuple[Issue, list[int]]:
    """Keep the smallest tape that still fails on the same side of the comparison."""
    decisions: list[int] = []
    best = choices
    while len(decisions) < 128:
        candidate = oracle.request(mode="shrink", choices=choices, decisions=decisions)
        if candidate is None:
            break
        if candidate == best:
            decisions.append(0)
            continue
        smaller = rerun(candidate)
        if smaller and smaller[0] == issue[0]:
            issue, best = smaller, candidate
            decisions.append(1)
        else:
            decisions.append(0)
    return issue, best

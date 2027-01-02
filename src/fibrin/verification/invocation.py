"""Call descriptions shared by individual functions and state sequences."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict

from . import cases
from .plan import FLOATS, Binding
from .process import Worker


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
        value = repr(display_value(p.element, data[f"a{i}"]))
        if f"s{i}" in data:
            value += f" (shape {data[f's{i}']})"
        args.append(p.name + "=" + value)
    return f"{binding.fn.name}({', '.join(args)})"


def outcome(b: Binding, reply: dict) -> str:
    if "trap" in reply:
        return f"trap {reply['trap']}"
    if "reply" in reply:
        raw = reply["reply"]
        if raw[0] == "error":
            return " ".join(v for v in raw[1:] if v)
        value = json.loads(raw[1])
    elif "error" in reply:
        err = reply["error"]
        return f"{err['name']}({err['message']!r})" + (f" {err['attrs']}" if err["attrs"] else "")
    elif "problem" in reply:
        return str(reply["problem"])
    else:
        value = reply["value"]
    return repr(display_value(b.result.element, value)) if b.result.kind != "array" else repr(value)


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

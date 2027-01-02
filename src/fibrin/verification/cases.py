"""Bounded typed fixtures from Blood tapes and compact, data-only replay tokens."""

from __future__ import annotations

import base64
import json
import math
from collections.abc import Iterator
from typing import Any, NamedTuple

from ..errors import FibrinError
from .plan import FLOATS, INTS, Argument, Binding

PREFIX = "fb1_"
MAX = (1 << 64) - 1


def _integer_bounds(ty: str) -> tuple[int, int]:
    half = 1 << (int(ty[1:]) - 1)
    return (0, half * 2 - 1) if ty[0] == "u" else (-half, half - 1)


def _scalar(ty: str, draw: int) -> Any:
    if ty == "str":
        strings = ["", "a", "é", "東京", "ab\0cd", "🧶", "e\u0301", "𝄞\n"]
        return strings[draw] if draw < len(strings) else format(draw, "x")
    if ty == "bool":
        return bool(draw % 2)
    if ty in FLOATS:
        edges = [0.0, 1.0, -1.0, -0.0, 0.5, -3.0, 2.0]
        return edges[draw] if draw < len(edges) else (draw % 257 - 128) / 8.0
    lo, hi = _integer_bounds(ty)
    special = [0, 1, 2, 3, 4, 5, 6, 7, max(lo, -3), lo, hi, max(lo, -1)]
    if draw < len(special):
        return special[draw]
    return draw % 64 if not lo else draw % 127 - 63


def width(b: Binding) -> int:
    return 2 + sum(1 if p.kind in ("scalar", "option") else 6 for p in b.args)


def boundary(b: Binding, trial: int) -> list[int]:
    # Interleave boundary cases with the draws from Blood's native tape.
    flags = trial % 4
    return [trial, flags, *[(trial + i) % 12 for i in range(width(b) - 2)]]


def _shape(param: Argument, selector: int) -> list[int]:
    if param.layout or param.kind == "array":
        return [[2, 3], [1, 2], [0, 2], [2, 2], [3, 1], [1, 1]][selector % 6]
    return [[1], [2], [0], [3], [6], [4]][selector % 6]


def case(b: Binding, choices: list[int]) -> dict[str, Any]:
    """Never execute replay text. Only numeric choices reach the generator."""
    words = iter(choices)
    shape_draw, flags = next(words, 0), next(words, 0)
    omitted = bool(flags & 1) and any(a.default or a.implicit_none for a in b.args)
    data: dict[str, Any] = {"omit": omitted, "numpy": bool(flags & 1)}
    for i, p in enumerate(b.args):
        if p.kind in ("scalar", "option"):
            draw = next(words, 0)
            data[f"a{i}"] = (
                None
                if p.kind == "option" and (draw % 4 == 0 or (omitted and p.implicit_none))
                else _scalar(p.element, draw)
            )
            continue
        shape = _shape(p, shape_draw)
        output = b.fn.output_like >= 0 and i == len(b.args) - 1
        if output:
            shape = data[f"s{b.fn.output_like}"]
        data[f"s{i}"] = shape
        values = [next(words, 0) for _ in range(6)]
        data[f"a{i}"] = [_scalar(p.element, 0 if output else v) for v in values[: math.prod(shape)]]
        if p.layout in ("layout", "view"):
            size = int(p.element[1:]) // 8
            rows, cols = shape
            reverse = p.layout == "view" and flags & 2 and rows > 1
            data[f"t{i}"] = [-cols * size if reverse else cols * size, size]
            data[f"o{i}"] = (rows - 1) * cols if reverse else 0
            data[f"z{i}"] = size
    data["allocate"] = bool(flags & 2)
    return data


def conversion_checks(b: Binding) -> Iterator[tuple[int, str, str]]:
    """Inputs that must be rejected by Python conversion, before calling Blood."""
    for i, p in enumerate(b.args):
        if p.kind == "slice":
            yield i, "wrong-dtype", "TypeError"
            if p.layout != "view":
                yield i, "strided", "BufferError"
            if p.mode == "mut":
                yield i, "readonly", "BufferError"
            continue
        if p.kind not in ("scalar", "option"):
            continue
        if p.element in INTS:
            yield i, "bool", "TypeError"
            yield i, "underflow", "OverflowError"
            yield i, "overflow", "OverflowError"
        if p.element == "bool":
            yield i, "integer", "TypeError"
        if p.element == "str":
            yield i, "surrogate", "UnicodeEncodeError"
        if p.element == "f32":
            yield i, "f32-overflow", "OverflowError"


class Replay(NamedTuple):
    name: str
    fingerprint: str
    choices: list[int]
    probe: int | None
    numpy: bool


def token(b: Binding, choices: list[int], probe: int | None, numpy: bool) -> str:
    saved = Replay(b.fn.name, b.fingerprint, choices, probe, numpy and (b.buffers or b.uses_numpy))
    data = json.dumps(saved, separators=(",", ":")).encode()
    return PREFIX + base64.urlsafe_b64encode(data).decode().rstrip("=")


def decode(raw: str) -> Replay:
    try:
        if not raw.startswith(PREFIX) or len(raw) > 8192:
            raise ValueError
        name, digest, choices, probe, numpy = json.loads(
            base64.b64decode(
                raw[len(PREFIX) :] + "=" * (-len(raw) % 4), altchars=b"-_", validate=True
            )
        )
        if not (
            isinstance(name, str)
            and isinstance(digest, str)
            and type(numpy) is bool
            and isinstance(choices, list)
            and len(choices) <= 146
            and all(type(x) is int and 0 <= x <= MAX for x in choices)
            and (probe is None or (type(probe) is int and 0 <= probe < 96))
        ):
            raise ValueError
        return Replay(name, digest, choices, probe, numpy)
    except (ValueError, TypeError, RecursionError) as exc:
        raise FibrinError("invalid Fibrin binding replay token") from exc

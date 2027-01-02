"""Bounded typed fixtures from Blood tapes and compact, data-only replay tokens."""

from __future__ import annotations

import base64
import json
import math
import struct
from collections.abc import Iterator
from typing import Any, NamedTuple

from ..errors import FibrinError
from .plan import FLOATS, INTS, Argument, Binding

PREFIX = "fb1_"
MAX = (1 << 64) - 1


def _integer_bounds(ty: str) -> tuple[int, int]:
    half = 1 << (int(ty[1:]) - 1)
    return (0, half * 2 - 1) if ty[0] == "u" else (-half, half - 1)


def from_bits(bits: int, ty: str) -> float:
    size = int(ty[1:]) // 8
    return struct.unpack("<f" if size == 4 else "<d", bits.to_bytes(size, "little"))[0]


def _scalar(ty: str, draw: int) -> Any:
    if ty == "py.Complex":
        # Both components visit the IEEE boundaries, with distinct random
        # components drawn from opposite halves of a tape word.
        imag = (draw + 1) % 11 if draw < 11 else draw >> 32
        return {"real": _scalar("f64", draw), "imag": _scalar("f64", imag)}
    if ty == "str":
        strings = ["", "a", "é", "東京", "ab\0cd", "🧶", "e\u0301", "𝄞\n", "ok", "bad"]
        return strings[draw] if draw < len(strings) else format(draw, "x")
    if ty == "bool":
        return bool(draw % 2)
    if ty in FLOATS:
        # Both workers receive the same exact IEEE value. JSON numeric
        # literals cannot represent NaN, infinity or all f32 roundings.
        edges = [0.0, 1.0, -1.0, -0.0, 0.5, -3.0, 2.0, 0.1, math.inf, -math.inf, math.nan]
        number = edges[draw] if draw < len(edges) else (draw % 257 - 128) / 8.0
        return int.from_bytes(struct.pack("<f" if ty == "f32" else "<d", number), "little")
    lo, hi = _integer_bounds(ty)
    special = [0, 1, 2, 3, 4, 5, 6, 7, max(lo, -3), lo, hi, max(lo, -1)]
    if draw < len(special):
        return special[draw]
    return draw % 64 if not lo else draw % 127 - 63


def width(b: Binding) -> int:
    return 2 + sum(1 if p.kind in ("scalar", "option") else 6 for p in b.args)


def boundary(b: Binding, trial: int) -> list[int]:
    # Interleave boundary cases with the draws from Blood's native tape.
    # Exercise the largest first argument with the actual Blood defaults.
    flags = 3 if trial == 10 else trial % 4
    return [trial, flags, *[(trial + i) % 12 for i in range(width(b) - 2)]]


def _shape(param: Argument, selector: int, numpy: bool) -> list[int]:
    if param.layout or param.kind == "array":
        # memoryview.cast cannot build empty multidimensional views.
        empty = [0, 2] if numpy else [0]
        return [
            [2, 3],
            [1, 2],
            empty,
            [2, 2],
            [3, 1],
            [1, 1],
            [],
            [1, 3, 2],
            [3],
            [2, 3],
            [2, 3],
            [2, 3],
        ][selector % 12]
    return [[1], [2], [0], [3], [6], [4]][selector % 6]


def _layout(shape: list[int], size: int, selector: int) -> tuple[list[int], int]:
    step = size
    strides = []
    for axis in reversed(shape):
        strides.append(step)
        step *= axis
    strides.reverse()
    if selector == 3:
        return [-strides[0], strides[1]], (shape[0] - 1) * shape[1]
    if selector == 9:
        return [size, shape[0] * size], 0
    if selector == 10:
        return [0, size], 0
    if selector == 11:
        return [strides[0], -size], shape[1] - 1
    return strides, 0


def case(b: Binding, choices: list[int], numpy: bool) -> dict[str, Any]:
    """Never execute replay text. Only numeric choices reach the generator."""
    words = iter(choices)
    shape_draw, flags = next(words, 0), next(words, 0)
    omitted = bool(flags & 1) and any(a.default or a.implicit_none for a in b.args)
    data: dict[str, Any] = {
        "omit": omitted,
        "numpy": bool(flags & 1),
        "storage": shape_draw % 12,
    }
    for i, p in enumerate(b.args):
        if p.kind in ("scalar", "option"):
            draw = next(words, 0)
            data[f"a{i}"] = (
                None
                if p.kind == "option" and (draw % 4 == 0 or (omitted and p.implicit_none))
                else _scalar(p.element, draw)
            )
            continue
        shape = _shape(p, shape_draw, numpy)
        output = b.fn.output_like >= 0 and i == len(b.args) - 1
        if output:
            shape = data[f"s{b.fn.output_like}"]
        data[f"s{i}"] = shape
        values = [next(words, 0) for _ in range(6)]
        if output:
            zero = {"real": 0, "imag": 0} if p.element == "py.Complex" else 0
            data[f"a{i}"] = [zero] * math.prod(shape)
        else:
            data[f"a{i}"] = [_scalar(p.element, v) for v in values[: math.prod(shape)]]
        if p.layout in ("layout", "view"):
            size = 16 if p.element == "py.Complex" else int(p.element[1:]) // 8
            selector = shape_draw % 12 if p.layout == "view" else 0
            if not numpy and selector >= 9:
                selector = 0
            data[f"t{i}"], data[f"o{i}"] = _layout(shape, size, selector)
            if selector == 10:
                # Broadcasting only needs the first row of physical storage.
                data[f"a{i}"] = data[f"a{i}"][: shape[1]]
            data[f"z{i}"] = size
    data["allocate"] = numpy and bool(flags & 2)
    return data


def conversion_checks(b: Binding, numpy: bool) -> Iterator[tuple[int, str, str]]:
    """Inputs that must be rejected by Python conversion, before calling Blood."""
    for i, p in enumerate(b.args):
        if p.kind == "slice":
            yield i, "wrong-dtype", "TypeError"
            if p.element not in ("i8", "u8"):
                yield i, "unaligned", "BufferError"
                if numpy:
                    yield i, "byte-swapped", "BufferError"
            if p.layout != "view":
                yield i, "strided", "BufferError"
            if p.mode == "mut":
                yield i, "readonly", "BufferError"
            if b.fn.output_like >= 0 and i == len(b.args) - 1:
                yield i, "wrong-shape", "ValueError"
            for j, q in enumerate(b.args[:i]):
                if (
                    q.kind == "slice"
                    and p.element == q.element
                    and bool(p.layout) == bool(q.layout)
                    and "mut" in (p.mode, q.mode)
                ):
                    yield i, f"alias-{j}", "BufferError"
                    yield i, f"overlap-{j}", "BufferError"
                    break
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
        if p.element == "py.Complex":
            yield i, "complex-text", "TypeError"
    # Keep earlier conversion indices stable for saved replay tokens.
    for i, p in enumerate(b.args):
        if p.kind == "array":
            yield i, "wrong-array-dtype", "TypeError"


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
            and (probe is None or (type(probe) is int and 0 <= probe < 256))
        ):
            raise ValueError
        return Replay(name, digest, choices, probe, numpy)
    except (ValueError, TypeError, RecursionError) as exc:
        raise FibrinError("invalid Fibrin binding replay token") from exc

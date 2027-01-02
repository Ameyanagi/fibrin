"""Choose service-free functions with a lossless reference representation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

from ..compiler import Build
from ..errors import FibrinError
from ..model import ExceptionDef, FailureShape, Function, Module
from ..signatures import parse_signature

INTS = {f"{prefix}{size}" for prefix in "iu" for size in (8, 16, 32, 64)}
FLOATS = {"f32", "f64"}
SCALARS = INTS | FLOATS | {"bool", "str"}
VALUES = SCALARS | {"py.Complex"}
STANDARD = {
    "std.Overflow",
    "std.DivByZero",
    "std.NotFound",
    "std.Malformed",
    "std.json.Bad",
    "std.sys.IoError",
    "std.os.Errno",
}


@dataclass(frozen=True)
class Value:
    kind: str
    element: str


@dataclass(frozen=True)
class Argument(Value):
    name: str
    mode: str
    keyword: bool
    default: bool
    implicit_none: bool
    layout: str


@dataclass(frozen=True)
class Failure:
    symbol: str
    exception: ExceptionDef | None
    shape: FailureShape | None


@dataclass
class Binding:
    fn: Function
    args: list[Argument]
    result: Value
    failures: dict[str, Failure]
    returns_result: bool
    rich: bool

    @property
    def fingerprint(self) -> str:
        data = asdict(self)
        # Type indices and docs can change when an unrelated export is added.
        # The resolved types for this specific signature are already in data.
        fn = data["fn"]
        del fn["doc"], fn["result"]
        for p in fn["args"]:
            del p["ty"]
        for failure in data["failures"].values():
            if exception := failure["exception"]:
                del exception["doc"]
                for variant in exception["variants"]:
                    del variant["doc"]
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:20]

    @property
    def uses_numpy(self) -> bool:
        # array.array lacks a complex buffer format on older Python versions.
        return self.result.kind == "array" or any(
            a.kind == "array" or (a.kind == "slice" and a.element == "py.Complex")
            for a in self.args
        )

    @property
    def buffers(self) -> bool:
        return any(a.kind == "slice" for a in self.args)


def _form(m: Module, index: int) -> Value:
    t = m.types[index]
    if t.kind in VALUES | {"()"}:
        return Value("scalar", t.kind)
    if t.kind == "bytes":
        return Value("bytes", "u8")
    if t.kind in ("Vec", "Option", "py.Array"):
        child = m.types[t.children[0]].kind
        if child in VALUES:
            return Value({"Vec": "vector", "Option": "option", "py.Array": "array"}[t.kind], child)
    raise ValueError(f"unsupported {t.blood}")


def _binding(m: Module, fn: Function, signature: str) -> Binding:
    if fn.owner >= 0 or fn.kind != "function":
        raise ValueError("requires a receiver or special dispatch")
    if fn.asyncio:
        raise ValueError("async function")
    decl = parse_signature(signature)
    if decl.needs or fn.providers or fn.services:
        raise ValueError("requires services")
    if decl.has_precondition:
        raise ValueError("has an input precondition")
    if any(a.kind in ("args", "kwargs") for a in fn.args):
        raise ValueError("variadic signature")
    if len(fn.args) > 24:
        raise ValueError("more than 24 arguments")
    result = m.types[fn.result]
    fallible = result.kind == "Result"
    if fn.failures and fallible:
        raise ValueError("combined fails and Result")
    failures = {}
    for failure in [result.failure] if fallible else fn.failures:
        exception = next((e for e in m.exceptions if e.symbol == failure), None)
        if not exception and failure not in {"py.Error", "str", "()", *STANDARD}:
            raise ValueError(f"opaque failure {failure}")
        if fn.show_error and exception and exception.variants:
            raise ValueError("custom enum display")
        shape = None
        if len(fn.failures) > 1:
            shape = next((s for s in m.failure_shapes if s.symbol == failure), None)
            if not shape:
                raise ValueError(f"cannot distinguish {failure} in a mixed failure list")
        failures[failure] = Failure(failure, exception, shape)
    args = []
    raw = [q for q in decl.params if q.ty != "py.Layout"]
    for p, q in zip(fn.args, raw, strict=True):
        v = Value("slice", p.view) if p.view else _form(m, p.ty)
        if v.element not in VALUES:
            raise ValueError(f"unsupported input {v.element}")
        args.append(
            Argument(
                v.kind,
                v.element,
                p.name,
                p.mode,
                p.kind == "kw",
                bool(p.fallback and q.default),
                bool(not q.default and p.fallback == ".None" and v.kind == "option"),
                p.layout,
            )
        )
        if (
            p.fallback
            and not q.default
            and not args[-1].implicit_none
            and not (fn.output_like >= 0 and p.name == "out")
        ):
            raise ValueError("custom Python defaults")
    value = _form(m, result.children[0] if fallible else fn.result)
    return Binding(fn, args, value, failures, fallible, m.rich_errors)


def plan(build: Build, spec: Module, selected: list[str]) -> tuple[list[Binding], list[str]]:
    wanted = set(selected)
    configured = {conf.name for conf in build.project.verify}
    missing = configured - {
        fn.name for fn in spec.functions if fn.kind == "function" and fn.owner < 0
    }
    if missing:
        raise FibrinError(f"unknown verification target {min(missing)!r} in [tool.fibrin.verify]")
    checks: list[Binding] = []
    skipped: list[str] = []
    for fn in spec.functions:
        if fn.kind != "function" or fn.owner >= 0 or (selected and fn.name not in selected):
            continue
        wanted.discard(fn.name)
        try:
            binding = _binding(spec, fn, build.outline[fn.symbol.replace("r#", "")]["sig"])
        except ValueError as exc:
            if selected or fn.name in configured:
                raise FibrinError(f"cannot verify {fn.name}: {exc}") from exc
            skipped.append(f"{fn.name} ({exc})")
            continue
        checks.append(binding)
    if wanted:
        raise FibrinError(f"unknown module function {min(wanted)!r}")
    skipped.extend(f"{c.name} (class)" for c in spec.classes if not selected and c.parent < 0)
    if not checks:
        raise FibrinError(
            "no comparable bindings found" + (". Skipped " + ", ".join(skipped) if skipped else "")
        )
    return checks, skipped

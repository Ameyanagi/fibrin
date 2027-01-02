"""Choose service-free functions with a lossless reference representation."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass

from ..compiler import Build
from ..errors import FibrinError
from ..model import _ARRAY_DTYPES, ExceptionDef, FailureShape, Function, Module, dispatch_arg
from ..signatures import RawParam, parse_signature
from ..verify_config import Verification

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
    shape: tuple[int, ...] = ()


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
    def draws(self) -> int:
        return 2 + sum(1 if p.kind in ("scalar", "option") else 6 for p in self.args)

    @property
    def label(self) -> str:
        if self.fn.overload:
            return f"{self.fn.name}[{_ARRAY_DTYPES[dispatch_arg(self.fn).view]}]"
        return self.fn.name

    @property
    def fingerprint(self) -> str:
        data = asdict(self)
        # Type indices and docs can change when an unrelated export is added.
        # The resolved types for this specific signature are already in data.
        fn = data["fn"]
        for a in data["args"]:
            del a["shape"]  # Present in fn.args for constrained bindings.
        del fn["doc"], fn["result"]
        # Group positions are local to the build. Keep old, unshaped replay
        # tokens valid while distinguishing the selected overload by its types.
        del fn["overloads"]
        if not fn["overload"]:
            del fn["overload"]
        if fn["owner"] >= 0:
            del fn["owner"]
        for p in fn["args"]:
            del p["ty"]
            if not p["shape"]:
                del p["shape"]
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
            a.kind == "array" or (a.kind == "slice" and a.element == "py.Complex") or 0 in a.shape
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


def binding_for(build: Build, m: Module, fn: Function) -> Binding:
    if fn.kind not in {"function", "constructor", "record", "method"}:
        raise ValueError("requires a receiver or special dispatch")
    if fn.asyncio:
        raise ValueError("async function")
    if fn.kind == "record":
        raw = [RawParam(p.name, m.types[p.ty].blood) for p in fn.args]
    else:
        decl = parse_signature(build.outline[fn.symbol.replace("r#", "")]["sig"])
        if decl.needs or fn.providers or fn.services:
            raise ValueError("requires services")
        if decl.has_precondition:
            raise ValueError("has an input precondition")
        raw = [q for q in decl.params if q.ty != "py.Layout"]
        if fn.kind == "method":
            raw = raw[1:]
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
    for p, q in zip(fn.args, raw, strict=True):
        if p.shape and math.prod(max(1, dim) for dim in p.shape) > 4096:
            raise ValueError(f"fixed dimensions of {p.name} exceed the 4096-element fixture limit")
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
                tuple(p.shape),
            )
        )
        if (
            p.fallback
            and not q.default
            and not args[-1].implicit_none
            and not (fn.output_like >= 0 and p.name == "out")
        ):
            raise ValueError("custom Python defaults")
    value = (
        Value("scalar", "()")
        if fn.kind in {"record", "constructor"}
        else _form(m, result.children[0] if fallible else fn.result)
    )
    return Binding(fn, args, value, failures, fallible, m.rich_errors)


@dataclass(frozen=True)
class Observation:
    name: str
    symbol: str
    value: Value


@dataclass(frozen=True)
class StateMachine:
    name: str
    symbol: str
    constructor: Binding
    methods: list[Binding]
    fields: list[Observation]
    steps: int
    reference: str

    @property
    def stride(self) -> int:
        return 1 + max(b.draws for b in self.methods)

    @property
    def draws(self) -> int:
        return self.constructor.draws + self.steps * self.stride

    @property
    def fingerprint(self) -> str:
        payload = [
            self.symbol,
            self.constructor.fingerprint,
            [b.fingerprint for b in self.methods],
            [asdict(field) for field in self.fields],
            self.steps,
            self.reference,
        ]
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:20]


def machine_for(
    build: Build, spec: Module, owner: int, config: Verification | None
) -> StateMachine:
    cls = spec.classes[owner]
    if cls.kind != "class" or cls.parent >= 0:
        raise ValueError("requires a top-level native class")
    if config and config.bounds:
        raise ValueError("bounds apply to module functions")
    members = [f for f in spec.functions if f.owner == owner]
    ctor = next((f for f in members if f.kind in ("record", "constructor")), None)
    if ctor is None:
        raise ValueError("no public constructor")
    fields = [
        Observation(f.name, f.symbol, _form(spec, f.result))
        for f in members
        if f.kind == "read_field"
    ]
    if not fields:
        raise ValueError("no public fields to observe")
    methods = {f.name: f for f in members if f.kind == "method" and f.receiver != "record"}
    names = config.methods if config and config.methods else tuple(sorted(methods))
    if not names:
        raise ValueError("no instance methods")

    def action(fn: Function) -> Binding:
        try:
            b = binding_for(build, spec, fn)
        except ValueError as exc:
            raise ValueError(f"{fn.name} {exc}") from exc
        if b.buffers or b.uses_numpy:
            raise ValueError(f"{fn.name} needs array or buffer arguments")
        return b

    if any(f.value.kind == "array" for f in fields):
        raise ValueError("array fields need explicit tests")
    actions = []
    for name in names:
        if name not in methods:
            raise ValueError(f"unknown instance method {name!r}")
        actions.append(action(methods[name]))
    namespace = ".".join("r#" + part for part in spec.namespace.split("."))
    machine = StateMachine(
        cls.name,
        f"{namespace}.r#{cls.symbol}",
        action(ctor),
        actions,
        fields,
        (config.steps if config else 0) or 6,
        config.reference if config else "",
    )
    if machine.draws > 146:
        raise ValueError(f"needs {machine.draws} draws. Reduce steps to fit 146 draws")
    return machine


def plan(
    build: Build, spec: Module, selected: list[str], replay_only: set[str]
) -> tuple[list[Binding], list[StateMachine], list[str]]:
    wanted = set(selected) | replay_only
    configured = {conf.name: conf for conf in build.project.verify}
    missing = (
        configured.keys()
        - {c.name for c in spec.classes if c.parent < 0}
        - {fn.name for fn in spec.functions if fn.kind == "function" and fn.owner < 0}
    )
    if missing:
        raise FibrinError(f"unknown verification target {min(missing)!r} in [tool.fibrin.verify]")
    checks: list[Binding] = []
    machines = []
    skipped: list[str] = []
    for fn in spec.functions:
        if fn.kind != "function" or fn.owner >= 0 or (selected and fn.name not in selected):
            continue
        wanted.discard(fn.name)
        try:
            config = configured.get(fn.name)
            if config and (config.methods or config.steps):
                raise ValueError("methods and steps require a class")
            binding = binding_for(build, spec, fn)
        except ValueError as exc:
            if selected or fn.name in configured:
                raise FibrinError(f"cannot verify {fn.name}: {exc}") from exc
            label = f"{fn.name}[{_ARRAY_DTYPES[dispatch_arg(fn).view]}]" if fn.overload else fn.name
            skipped.append(f"{label} ({exc})")
            continue
        checks.append(binding)
    for owner, cls in enumerate(spec.classes):
        if cls.parent >= 0 or (selected and cls.name not in selected):
            continue
        if cls.name not in wanted and cls.name not in configured:
            skipped.append(f"{cls.name} (class)")
            continue
        wanted.discard(cls.name)
        try:
            machines.append(machine_for(build, spec, owner, configured.get(cls.name)))
        except ValueError as exc:
            raise FibrinError(f"cannot verify {cls.name}: {exc}") from exc
    if wanted:
        raise FibrinError(f"unknown module function or class {min(wanted)!r}")
    if not checks and not machines:
        raise FibrinError(
            "no comparable bindings found" + (". Skipped " + ", ".join(skipped) if skipped else "")
        )
    return checks, machines, skipped

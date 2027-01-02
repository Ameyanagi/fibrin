"""Resolve a compiler interface into the typed input for the Blood generator."""

from __future__ import annotations

import builtins
import inspect
import re
from dataclasses import dataclass, field
from typing import Any

from .errors import FibrinError
from .signatures import (
    MISSING,
    Declaration,
    RawParam,
    blood_literal,
    default_value,
    directives,
    identifier,
    parse_signature,
    python_name,
    python_signature,
    split_top,
    validate_options,
)


@dataclass
class Type:
    blood: str
    kind: str
    hint: str
    children: list[int] = field(default_factory=list)
    tag: int = -1
    read: bool = False
    write: bool = False
    traced: bool = False
    failure: str = ""
    fallible: bool = False
    references: list[TracedField] = field(default_factory=list)
    variants: list[HiddenVariant] = field(default_factory=list)


@dataclass
class Param:
    name: str
    ty: int
    kind: str
    mode: str
    fallback: str
    display: str
    view: str = ""
    layout: str = ""
    shape: list[int] = field(default_factory=list)


@dataclass
class Function:
    symbol: str
    name: str
    kind: str
    args: list[Param]
    result: int
    owner: int = -1
    receiver: str = ""
    failures: list[str] = field(default_factory=list)
    error: str = ""
    doc: str = ""
    nogil: bool = False
    asyncio: bool = False
    show_error: bool = False
    borrow: bool = False
    output_like: int = -1
    services: list[str] = field(default_factory=list)
    providers: list[str] = field(default_factory=list)
    overload: bool = False
    overloads: list[int] = field(default_factory=list)

    @property
    def inplace(self) -> bool:
        # Mirror the numeric slot names in generator/src/protocols.blood.
        return self.kind == "method" and self.name in {
            "__iadd__",
            "__isub__",
            "__imul__",
            "__imatmul__",
            "__itruediv__",
            "__ifloordiv__",
            "__imod__",
            "__idivmod__",
            "__ilshift__",
            "__irshift__",
            "__iand__",
            "__ior__",
            "__ixor__",
            "__ipow__",
        }


@dataclass
class TracedField:
    name: str
    ty: int


@dataclass
class HiddenVariant:
    name: str
    members: list[str]
    named: bool


@dataclass
class Class:
    symbol: str
    name: str
    kind: str
    doc: str
    members: list[str] = field(default_factory=list)
    subclass: bool = False
    frozen: bool = False
    dynamic: bool = False
    references: list[TracedField] = field(default_factory=list)
    parent: int = -1
    variant: str = ""
    named: bool = False
    aliases: list[str] = field(default_factory=list)
    record: bool = False
    order: bool = False
    kw_only: bool = False
    shared: bool = False


@dataclass
class ErrorDetail:
    source: str
    name: str
    ty: str
    optional: bool


@dataclass
class ErrorVariant:
    name: str
    args: list[str]
    fields: list[str] = field(default_factory=list)
    alias: str = ""
    doc: str = ""
    details: list[ErrorDetail] = field(default_factory=list)


@dataclass
class FailureShape:
    """Concrete patterns needed to distinguish types in a mixed failure row."""

    symbol: str
    fields: list[str] = field(default_factory=list)
    variants: list[HiddenVariant] = field(default_factory=list)


@dataclass
class ExceptionDef:
    name: str
    base: str
    doc: str
    symbol: str = ""
    message: bool = False
    variants: list[ErrorVariant] = field(default_factory=list)
    details: list[ErrorDetail] = field(default_factory=list)


@dataclass
class Module:
    name: str
    namespace: str
    version: str
    doc: str
    types: list[Type] = field(default_factory=list)
    classes: list[Class] = field(default_factory=list)
    functions: list[Function] = field(default_factory=list)
    exceptions: list[ExceptionDef] = field(default_factory=list)
    rich_errors: bool = False
    failure_shapes: list[FailureShape] = field(default_factory=list)


_SCALAR = {
    "bool": "bool",
    "str": "str",
    "f32": "float",
    "f64": "float",
    "py.Object": "Any",
    "py.Error": "BaseException",
    "py.Buffer": "Buffer",
    "py.Complex": "complex",
    "py.Slice": "slice",
    "std.bigint.BigInt": "int",
    "std.Uuid": "_uuid.UUID",
    "std.path.OsPath": "_pathlib.Path",
    "std.time.Date": "_datetime.date",
    "std.time.TimeOfDay": "_datetime.time",
    "std.time.DateTime": "_datetime.datetime",
    "std.time.Duration": "_datetime.timedelta",
    "std.time.Timestamp": "_datetime.datetime",
    "std.bytes.Bytes": "bytes",
    "()": "None",
    **{f"{prefix}{bits}": "int" for prefix in "iu" for bits in (8, 16, 32, 64)},
}

_ARRAY_DTYPES = {
    **{
        f"{s}{n}": f"{name}{n}"
        for s, name in (("i", "int"), ("u", "uint"))
        for n in (8, 16, 32, 64)
    },
    "f32": "float32",
    "f64": "float64",
    "py.Complex": "complex128",
    "bool": "bool_",
}

# A Python boolean buffer can contain noncanonical truthy bytes. Normalize
# these in the owned conversion before Blood ever observes a bool.
_SLICE_ELEMENTS = _ARRAY_DTYPES.keys() - {"bool"}
_KERNEL_SCALARS = _SLICE_ELEMENTS | {"bool"}

_ERROR_SCALARS = (_KERNEL_SCALARS - {"py.Complex"}) | {"str"}
_STANDARD_FAILURES = {
    "std.Malformed": ["at"],
    "std.NotFound": [],
    "std.Overflow": [],
    "std.DivByZero": [],
    "std.json.Bad": ["at", "field", "expected", "found"],
    "std.os.Errno": ["code"],
    "std.sys.IoError": ["kind", "path"],
}

# The services wired by Blood's lazy std.sys.Host provider. The compiler
# checks the selected package's grants when it instantiates each provider.
HOST_SERVICES = {
    f"std.sys.{name}"
    for name in [
        "Fs",
        "Clock",
        "Process",
        "Net",
        "Unix",
        "Dns",
        "Poll",
        "Signals",
        "Env",
        "Stdio",
        "Tty",
        "Random",
        "TlsRoots",
    ]
}

_PARAM_KIND = {
    inspect.Parameter.POSITIONAL_ONLY: "pos",
    inspect.Parameter.POSITIONAL_OR_KEYWORD: "normal",
    inspect.Parameter.KEYWORD_ONLY: "kw",
    inspect.Parameter.VAR_POSITIONAL: "args",
    inspect.Parameter.VAR_KEYWORD: "kwargs",
}


def _key(ty: str) -> str:
    return (
        re.sub(r"\s+", "", ty).removeprefix("std.")
        if ty.startswith(("std.Vec<", "std.Map<", "std.Set<", "std.Option<", "std.Result<"))
        else re.sub(r"\s+", "", ty)
    )


def _symbol(name: str) -> str:
    # A bare identifier in the reflection output may have been escaped in Blood.
    return ".".join(f"r#{part}" for part in name.split("."))


def _is_builtin_error(name: str) -> bool:
    cls = getattr(builtins, name, None)
    return isinstance(cls, type) and issubclass(cls, BaseException)


def _check_message_constructor(name: str) -> None:
    if name in {
        "BaseExceptionGroup",
        "ExceptionGroup",
        "UnicodeDecodeError",
        "UnicodeEncodeError",
        "UnicodeTranslateError",
    }:
        raise FibrinError(f"{name} cannot be constructed from a single error message")


def _private_fields(item: dict) -> set[str]:
    # Blood lists private fields in member_docs without marking them there.
    return set(re.findall(r"^\s+priv (?:r#)?(\w+):", item.get("text", ""), re.MULTILINE))


def _error_member(name: str, base: str, used: set[str]) -> str:
    identifier(name, "exception member")
    if name.startswith("__") or hasattr(getattr(builtins, base), name):
        raise FibrinError(f"{name!r} is reserved by {base}. Choose a different @py(name=...)")
    if name in used:
        raise FibrinError(f"duplicate exception member {name!r}")
    used.add(name)
    return name


def _error_details(
    exc: ExceptionDef, members: list[dict], private: set[str], variant: bool = False
) -> list[ErrorDetail]:
    details = []
    used: set[str] = set()
    for i, part in enumerate(members):
        raw = part["name"]
        if raw in private:
            continue
        _, opts = directives(part.get("doc", ""))
        validate_options(opts, "readonly")
        if opts.get("skip"):
            continue
        ty = _key(part["ty"])
        if raw == "message" and ty == "str":
            if not variant:
                exc.message = True
            continue
        optional = ty.startswith("Option<") and ty.endswith(">")
        if optional:
            ty = ty[7:-1]
        if ty not in _ERROR_SCALARS:
            continue
        name = _error_member(opts.get("name", python_name(raw)), exc.base, used)
        details.append(ErrorDetail(str(i) if variant else raw, name, ty, optional))
    return details


def _payload(member: dict) -> tuple[list[str], list[str]]:
    """Recover named or positional payloads from the compiler's enum interface."""
    payload = member.get("ty", "")
    args = split_top(payload[1:-1]) if payload else []
    if not payload.startswith("{"):
        return [], args
    fields = [part.partition(":")[0].strip() for part in args]
    return fields, [part.partition(":")[2].strip() for part in args]


def _variant_shape(member: dict) -> tuple[HiddenVariant, list[str]]:
    names, args = _payload(member)
    keys = names or [str(i) for i in range(len(args))]
    return HiddenVariant(member["name"], keys, bool(names)), args


def _error_variants(exc: ExceptionDef, members: list[dict], rich: bool) -> list[ErrorVariant]:
    variants = []
    used: set[str] = set()
    for member in members:
        fields, args = _payload(member)
        v = ErrorVariant(member["name"], args, fields)
        variants.append(v)
        if not rich:
            continue
        v.doc, config = directives(member.get("doc", ""))
        validate_options(config)
        if config.get("skip"):
            raise FibrinError("all variants of a mapped error must be visible")
        v.alias = _error_member(config.get("name", python_name(v.name)), exc.base, used)
        names = fields or (["value"] if len(args) == 1 else [f"item{i}" for i in range(len(args))])
        payload = [{"name": key, "ty": ty} for key, ty in zip(names, args, strict=True)]
        v.details = _error_details(exc, payload, set(), variant=True)
    return variants


def resolve_services(
    needs: list[str], namespace: str, host: bool, externs: frozenset[str]
) -> tuple[list[str], list[str]]:
    """Return additional requirements and providers for a checked entry point."""
    services = [name for name in needs if name != "py.Python"]
    external = [
        name
        for name in services
        if (_key(name) if "." in name else f"{namespace}.{_key(name)}") in externs
    ]
    if set(services) - HOST_SERVICES - set(external):
        raise FibrinError(
            f"unsupported services {services}. Use py.Python, std.sys.Host services "
            "or an extern service declared in the package or its dependencies"
        )
    if services and not host:
        raise FibrinError(
            f"unsupported services {services} in a manifest-free project. "
            "Select a package.blood with manifest-path and grant its required caps"
        )
    providers = (["std.sys.Host"] if set(services) & HOST_SERVICES else []) + external
    return services, providers


def _shape(opts: dict) -> list[int]:
    if "rank" in opts and "shape" in opts:
        raise FibrinError("shape specifies the rank already")
    if "rank" in opts:
        rank = opts["rank"]
        if not re.fullmatch(r"[1-9][0-9]?", rank) or int(rank) > 64:
            raise FibrinError("rank must be an integer from 1 to 64")
        return [-1] * int(rank)
    if "shape" not in opts:
        return []
    dims = []
    for token in opts["shape"].split(","):
        token = token.strip()
        if token == "*":
            dims.append(-1)
        elif re.fullmatch(r"[0-9]{1,18}", token):
            dims.append(int(token))
        else:
            raise FibrinError('use nonnegative dimensions or * in shape, for example shape="*,2"')
    if len(dims) > 64:
        raise FibrinError("shape supports up to 64 dimensions")
    return dims


def dispatch_arg(fn: Function) -> Param:
    return next(p for p in fn.args if p.view)


def _check_overload(m: Module, indices: list[int], fn: Function) -> None:
    """A single binder and one export must suffice to select a unique implementation."""
    first = m.functions[indices[0]]
    key = dispatch_arg(fn)
    if any(dispatch_arg(m.functions[i]).view == key.view for i in indices):
        raise FibrinError(f"duplicate {fn.name} overload for {key.view} on the first buffer")
    if first.output_like != fn.output_like or len(first.args) != len(fn.args):
        raise FibrinError(f"{fn.name} overloads must have the same Python signature and out policy")
    for a, b in zip(first.args, fn.args, strict=True):
        if (a.name, a.kind, a.mode, a.layout, a.display, bool(a.view), a.shape) != (
            b.name,
            b.kind,
            b.mode,
            b.layout,
            b.display,
            bool(b.view),
            b.shape,
        ) or (a.display == "..." and a.fallback != b.fallback):
            raise FibrinError(
                f"{fn.name} overloads must agree on {a.name}, defaults, shape and buffer access"
            )
        if (
            not a.view
            and a.ty != b.ty
            and {m.types[a.ty].blood, m.types[b.ty].blood} != {"f32", "f64"}
        ):
            raise FibrinError(
                f"{fn.name} overloads need the same scalar type or f32/f64 for {a.name}"
            )


class Interface:
    def __init__(
        self,
        module: Module,
        explicit: bool = False,
        *,
        host: bool = False,
        externs: frozenset[str] = frozenset(),
    ):
        self.mod = module
        self.explicit = explicit
        self.host = host
        self.externs = externs
        self.class_ids: dict[str, int] = {}
        self.type_ids: dict[str, int] = {}
        self.private_types: dict[str, list[HiddenVariant]] = {}
        self.declarations: dict[str, dict] = {}
        self.names: set[tuple[int, str]] = {(-1, "__version__")}
        self.overloads: dict[str, list[int]] = {}
        self.properties: dict[tuple[int, str], set[str]] = {}
        self.init = False

    def reserve(self, name: str, owner: int = -1) -> None:
        if owner >= 0 and name in {"__class__", "__weakref__", "__dict__", "__new__"}:
            raise FibrinError(f"{name} is reserved by Python. Choose a different export name")
        if (owner, name) in self.names:
            raise FibrinError(f"duplicate Python export {name!r}")
        self.names.add((owner, name))

    def local(self, ty: str) -> str:
        return _key(ty).removeprefix(self.mod.namespace + ".")

    def failure(self, ty: str) -> str:
        name = self.local(ty)
        if (
            self.mod.rich_errors
            and name not in self.declarations
            and "." not in name
            and f"std.{name}" in _STANDARD_FAILURES
        ):
            return f"std.{name}"
        return name

    def resolve(self, ty: str, *, read: bool = False, write: bool = False) -> int:
        key = self.local(ty)
        if key not in self.type_ids:
            item = self._type(key)
            self.type_ids[key] = len(self.mod.types)
            self.mod.types.append(item)
        index = self.type_ids[key]
        self._use(index, read, write)
        return index

    def _use(self, index: int, read: bool, write: bool) -> None:
        item = self.mod.types[index]
        if read and item.kind in ("()", "Result"):
            raise FibrinError(f"{item.blood} is a return type only")
        if write and item.kind == "py.Buffer":
            raise FibrinError("py.Buffer is an input view. Return py.Object or bytes instead")
        if (not read or item.read) and (not write or item.write):
            return
        item.read |= read
        item.write |= write
        for child in item.children:
            self._use(child, read, write)

    def _type(self, ty: str) -> Type:
        if ty in _SCALAR:
            return Type(ty, ty, _SCALAR[ty])
        if ty in self.class_ids:
            tag = self.class_ids[ty]
            cls = self.mod.classes[tag]
            return Type(ty, cls.kind, cls.name, tag=tag)
        if ty in self.private_types:
            return Type(ty, "private", "Any", variants=self.private_types[ty])
        if ty.startswith("(") and ty.endswith(")"):
            children = [self.resolve(t) for t in split_top(ty[1:-1])]
            if len(children) < 2:
                raise FibrinError("tuple types need at least two elements")
            parts = [self.mod.types[i] for i in children]
            return Type(
                "(" + ", ".join(t.blood for t in parts) + ")",
                "tuple",
                "tuple[" + ", ".join(t.hint for t in parts) + "]",
                children,
            )
        if ty.startswith("[") and ty.endswith("]") and ";" not in ty:
            ty = "Vec<" + ty[1:-1] + ">"
        if ty == "Vec<u8>":
            return Type(ty, "bytes", "bytes")
        kind, _, rest = ty.partition("<")
        if kind == "py.Array" and rest.endswith(">"):
            scalar = rest[:-1]
            if scalar not in _ARRAY_DTYPES:
                raise FibrinError(
                    f"unsupported array element type {scalar!r}. Expected a fixed-width number, bool or py.Complex"
                )
            hint = f"_npt.NDArray[_np.{_ARRAY_DTYPES[scalar]}]"
            return Type(ty, kind, hint, [self.resolve(scalar)])
        if kind in ("Vec", "Set", "Map", "Option", "Result") and rest.endswith(">"):
            raw = split_top(rest[:-1])
            if len(raw) != (2 if kind in ("Map", "Result") else 1):
                raise FibrinError(f"invalid type {ty}")
            if kind == "Result":
                child = self.resolve(raw[0])
                return Type(
                    ty, kind, self.mod.types[child].hint, [child], failure=self.failure(raw[1])
                )
            children = [self.resolve(t) for t in raw]
            parts = [self.mod.types[i] for i in children]
            body = ", ".join(t.blood for t in parts)
            hints = ", ".join(t.hint for t in parts)
            if kind == "Option":
                hint = f"{hints} | None"
            else:
                generic = {"Vec": "list", "Map": "dict", "Set": "set"}[kind]
                hint = f"{generic}[{hints}]"
            return Type(f"{kind}<{body}>", kind, hint, children)
        raise FibrinError(
            f"unsupported public type {ty!r}. Use py.Object for dynamic objects or @py(skip) to hide a helper"
        )

    def add_exception(self, name: str, base: str = "Exception", doc: str = "") -> ExceptionDef:
        identifier(name, "exception name")
        if not _is_builtin_error(base):
            raise FibrinError(f"unknown exception base {base!r}")
        if self.mod.rich_errors:
            _check_message_constructor(base)
        if _is_builtin_error(name):
            raise FibrinError(f"custom exception shadows Python's {name}")
        self.reserve(name)
        exc = ExceptionDef(name, base, doc)
        self.mod.exceptions.append(exc)
        return exc

    def add_type(self, item: dict, doc: str, opts: dict) -> None:
        if "exception" in opts:
            validate_options(opts, strings="exception")
        elif item["kind"] == "enum":
            validate_options(opts, "int_enum")
        else:
            validate_options(opts, "frozen subclass dict record order kw_only")
            if opts.get("order") and not opts.get("record"):
                raise FibrinError("order requires @py(record)")
        symbol = item["name"].split(".")[-1]
        name = identifier(opts.get("name", python_name(symbol)))
        members = item.get("member_docs", [])
        if "exception" in opts:
            exc = self.add_exception(name, opts["exception"], doc)
            exc.symbol = symbol
            if item["kind"] == "enum":
                exc.variants = _error_variants(exc, members, self.mod.rich_errors)
            elif self.mod.rich_errors:
                exc.details = _error_details(exc, members, _private_fields(item))
            else:
                exc.message = any(p["name"] == "message" and p["ty"] == "str" for p in members)
            return
        kind = "class"
        variants = []
        aliases = []
        if item["kind"] == "enum":
            kind = "int_enum" if opts.get("int_enum") else "enum"
            if any("ty" in part for part in members):
                if opts.get("int_enum"):
                    raise FibrinError("int_enum requires an enum without payloads")
                kind = "union"
            for part in members:
                _, config = directives(part.get("doc", ""))
                validate_options(config)
                if config.get("skip"):
                    raise FibrinError("all variants of an exported enum must be visible")
                alias = identifier(config.get("name", python_name(part["name"])))
                if alias in aliases:
                    raise FibrinError(f"duplicate variant name {alias!r}")
                if alias.startswith("__") and alias.endswith("__"):
                    raise FibrinError(f"reserved variant name {alias!r}")
                variants.append(part["name"])
                aliases.append(alias)
            if not variants:
                raise FibrinError("an exported enum must have members")
        self.reserve(name)
        self.class_ids[symbol] = len(self.mod.classes)
        self.mod.classes.append(
            Class(
                symbol,
                name,
                kind,
                doc,
                variants,
                opts.get("subclass", False),
                kind == "union" or opts.get("frozen", False),
                opts.get("dict", False),
                aliases=aliases,
                record=opts.get("record", False),
                order=opts.get("order", False),
                kw_only=opts.get("kw_only", False),
            )
        )

    def variants(self, item: dict) -> None:
        """Make each payload variant a frozen native class nested in its enum."""
        symbol = item["name"].split(".")[-1]
        if symbol not in self.class_ids:
            return
        parent = self.class_ids[symbol]
        base = self.mod.classes[parent]
        if base.kind != "union":
            return
        for member, name in zip(item["member_docs"], base.aliases, strict=True):
            doc, _ = directives(member.get("doc", ""))
            raw = member["name"]
            fields, args = _payload(member)
            owner = len(self.mod.classes)
            cls = Class(
                symbol,
                name,
                "class",
                doc,
                frozen=True,
                parent=parent,
                variant=raw,
                named=bool(fields),
                record=True,
            )
            self.mod.classes.append(cls)
            self.reserve(name, parent)
            params = []
            for index, ty in enumerate(args):
                if re.search(r"\bpy\.Buffer\b", ty):
                    raise FibrinError(f"{raw}: py.Buffer only lives for one call")
                field_name = (
                    fields[index] if fields else "value" if len(args) == 1 else f"item{index}"
                )
                attr = python_name(field_name)
                cls.members.append(field_name)
                params.append(RawParam(attr, ty))
                self.add_property(
                    Function(
                        field_name,
                        attr,
                        "read_field",
                        [],
                        self.resolve(ty, write=True),
                        owner,
                        "read",
                    )
                )
            self.reserve("__init__", owner)
            self.mod.functions.append(
                Function(
                    _symbol(f"{symbol}.{raw}"),
                    "__init__",
                    "record",
                    self.parameters(params, {}),
                    self.resolve(symbol, write=True),
                    owner,
                )
            )

    def parameters(self, raw: list[RawParam], opts: dict) -> list[Param]:
        # A py.Layout immediately after a slice describes that same export.
        # It never consumes a Python argument or appears in its signature.
        layouts: set[int] = set()
        visible: list[RawParam] = []
        for item in raw:
            if self.local(item.ty) != "py.Layout":
                visible.append(item)
                continue
            index = len(visible) - 1
            if (
                not opts.get("borrow")
                or index < 0
                or index in layouts
                or not self.local(visible[-1].ty).startswith("[")
                or item.mode
                or item.default
            ):
                raise FibrinError("py.Layout must follow one borrowed numeric slice")
            layouts.add(index)
        raw = visible
        custom = "signature" in opts
        if any(key in opts for key in ("nd", "out", "like")) and not opts.get("borrow"):
            raise FibrinError("nd, out and like require @py(borrow)")
        if ("out" in opts or "like" in opts) and (
            not opts.get("out")
            or not opts.get("like")
            or not raw
            or raw[-1].name != opts["out"]
            or raw[-1].mode != "mut"
            or custom
            or any(p.name == "out" for p in raw[:-1])
        ):
            raise FibrinError(
                'use @py(borrow, out="dest", like="source") with a final mut slice and no custom signature'
            )
        if custom and opts.get("kw_only"):
            raise FibrinError("put '*' in the signature instead of combining signature and kw_only")
        if custom:
            params = python_signature(opts["signature"])
            if len(params) != len(raw):
                raise FibrinError("Python signature and Blood argument counts differ")
        else:
            trailing = True
            for p in reversed(raw):
                if not p.default and self.local(p.ty).startswith("Option<") and trailing:
                    p.default = ".None"
                if not p.default:
                    trailing = False
            kind = (
                inspect.Parameter.KEYWORD_ONLY
                if opts.get("kw_only")
                else inspect.Parameter.POSITIONAL_OR_KEYWORD
            )
            params = [
                inspect.Parameter(p.name, kind, default=default_value(p.default)) for p in raw
            ]
            if "out" in opts:
                params[-1] = inspect.Parameter("out", inspect.Parameter.KEYWORD_ONLY, default=None)
            try:
                inspect.Signature(params)
            except ValueError as exc:
                raise FibrinError(str(exc)) from exc

        result: list[Param] = []
        for p, param in zip(raw, params, strict=True):
            view = ""
            layout = ""
            is_output = "out" in opts and p is raw[-1]
            if opts.get("borrow"):
                ty_name = self.local(p.ty)
                as_view = ty_name.startswith("py.View<") and ty_name.endswith(">")
                if as_view or (ty_name.startswith("[") and ty_name.endswith("]")):
                    view = ty_name[8:-1] if as_view else ty_name[1:-1]
                    if as_view and p.mode:
                        raise FibrinError("py.View is read-only. Use a mut slice for writable data")
                    if as_view:
                        layout = "view"
                    elif len(result) in layouts:
                        layout = "layout"
                    elif opts.get("nd"):
                        layout = "nd"
                    if view not in _SLICE_ELEMENTS or p.mode == "move":
                        raise FibrinError(
                            "borrow requires slices of fixed-width integers, floats or py.Complex"
                        )
                    if p.default or (param.default is not MISSING and not is_output):
                        raise FibrinError("a borrowed slice cannot have a default")
                elif ty_name not in _KERNEL_SCALARS:
                    raise FibrinError("borrow accepts numeric slices and scalar arguments only")
                if _PARAM_KIND[param.kind] in ("args", "kwargs"):
                    raise FibrinError("borrow cannot be used with a variadic signature")
            if p.mode == "mut" and not view:
                raise FibrinError(
                    "only the class receiver may be mut. Use py.Buffer or @py(borrow) with a numeric slice"
                )
            ty = self.resolve(f"[{view}]" if view else p.ty, read=not opts.get("borrow"))
            resolved = self.mod.types[ty]
            param_kind = _PARAM_KIND[param.kind]
            if param_kind == "args" and resolved.kind not in ("Vec", "py.Object"):
                raise FibrinError("*args needs Vec<T> or py.Object")
            if param_kind == "kwargs" and not (
                resolved.blood.startswith("Map<str,") or resolved.kind == "py.Object"
            ):
                raise FibrinError("**kwargs needs Map<str, T> or py.Object")
            if is_output:
                fallback = "None"
            elif custom and param.default is not MISSING:
                fallback = blood_literal(param.default, resolved.blood)
            else:
                fallback = "" if custom else p.default
            display = (
                ""
                if param.default is MISSING
                else ("..." if param.default is Ellipsis else ascii(param.default))
            )
            result.append(
                Param(param.name, ty, param_kind, p.mode, fallback, display, view, layout)
            )
        return result

    def add_property(self, fn: Function) -> None:
        if fn.name == "__init__":
            raise FibrinError("__init__ is reserved for the constructor")
        prop = (fn.owner, fn.name)
        mode = "get" if fn.kind in ("get", "read_field") else "set"
        if prop not in self.properties:
            self.reserve(fn.name, fn.owner)
            self.properties[prop] = set()
        if mode in self.properties[prop]:
            raise FibrinError(f"duplicate {mode} for property {fn.name!r}")
        self.properties[prop].add(mode)
        self.mod.functions.append(fn)

    def fields(self, item: dict) -> None:
        symbol = item["name"].split(".")[-1]
        if symbol not in self.class_ids:
            return
        owner = self.class_ids[symbol]
        cls = self.mod.classes[owner]
        if cls.kind != "class":
            return
        constructor = []
        complete = True
        private = _private_fields(item)
        unit = self.resolve("()", write=True)
        for part in item.get("member_docs", []):
            field_name = part["name"]
            # A field assignment must preserve even the unexported members.
            cls.members.append(field_name)
            if re.search(r"\bpy\.Buffer\b", part["ty"]):
                raise FibrinError(
                    f"{field_name}: py.Buffer only lives for one call. "
                    "Store a py.Object and call .buffer() when needed"
                )
            doc, opts = directives(part.get("doc", ""))
            validate_options(opts, "readonly")
            if field_name in private or opts.get("skip"):
                complete = False
                continue
            name = identifier(opts.get("name", python_name(field_name)))
            readonly = cls.frozen or opts.get("readonly", False)
            field_type = self.resolve(part["ty"], read=not readonly, write=True)
            descriptor = f"r#{field_name}"
            self.add_property(
                Function(
                    descriptor,
                    name,
                    "read_field",
                    [],
                    field_type,
                    owner,
                    "read",
                    doc=doc,
                )
            )
            if not readonly:
                arg = Param("value", field_type, "normal", "move", "", "")
                self.add_property(
                    Function(descriptor, name, "write_field", [arg], unit, owner, "mut")
                )
            constructor.append(RawParam(name, part["ty"]))
        if complete and not any(
            f.owner == owner and f.kind == "constructor" for f in self.mod.functions
        ):
            self.reserve("__init__", owner)
            self.mod.functions.append(
                Function(
                    symbol,
                    "__init__",
                    "record",
                    self.parameters(constructor, {"kw_only": cls.kw_only}),
                    self.resolve(symbol, write=True),
                    owner,
                )
            )

        elif cls.record or cls.kw_only:
            raise FibrinError("record and kw_only require an automatic public-field constructor")

    def record_methods(self, owner: int, cls: Class) -> None:
        """Use ordinary native dispatch and stubs for synthesized record methods."""
        obj = self.resolve("py.Object", read=True, write=True)
        other = Param("other", obj, "pos", "", "", "")
        changes = Param("changes", obj, "kwargs", "", "", "")

        def add(name: str, result: str, *args: Param) -> None:
            self.reserve(name, owner)
            self.mod.functions.append(
                Function(
                    "",
                    name,
                    "method",
                    list(args),
                    self.resolve(result, write=True),
                    owner,
                    receiver="record",
                )
            )

        for name in ("__eq__", "__ne__", "__hash__", "__lt__", "__le__", "__gt__", "__ge__"):
            if (owner, name) in self.names or (
                cls.parent >= 0 and (cls.parent, name) in self.names
            ):
                raise FibrinError(f"{cls.name}: {name} conflicts with record comparisons")
        if (owner, "__repr__") not in self.names and (cls.parent, "__repr__") not in self.names:
            add("__repr__", "str")
        add("__eq__", "py.Object", other)
        if cls.order:
            for name in ("__lt__", "__le__", "__gt__", "__ge__"):
                add(name, "py.Object", other)
        if cls.frozen:
            add("__hash__", "i64")
        add("__getnewargs_ex__", "py.Object")
        add("__replace__", "py.Object", changes)

    def trace_fields(self, structs: dict[str, list[dict]]) -> None:
        """Follow stored handles through aggregates, including private fields.

        Compute a fixed point so forward references and recursive types work.
        Private Blood-only fields without any py.Object need no conversion.
        """
        roots = {"py.Object", "py.Error", "py.Buffer"}
        fields: dict[str, dict[str, str]] = {}
        for fn in self.mod.functions:
            if fn.kind != "record":
                continue
            cls = self.mod.classes[fn.owner]
            if cls.parent < 0:
                continue
            structs.setdefault(cls.symbol, []).extend(
                {"name": f"{cls.variant}.{name}", "ty": self.mod.types[p.ty].blood}
                for name, p in zip(cls.members, fn.args, strict=True)
            )
        # Store fixed-size records directly. A read of an owning container
        # or text must cost the same regardless of its size.
        owning = {
            "str",
            "Vec",
            "Map",
            "Set",
            "Box",
            "std.Vec",
            "std.Map",
            "std.Set",
            "std.Box",
            "py.Error",
            "py.Array",
            "std.bytes.Bytes",
            "std.bigint.BigInt",
            "std.path.OsPath",
        }
        while True:
            before = len(roots), len(owning)
            for symbol, members in structs.items():
                for member in members:
                    ty = member.get("ty", "")
                    names = {self.local(n) for n in re.findall(r"(?:\w+\.)*\w+", ty)}
                    if names & owning:
                        owning.add(symbol)
                    if names & roots:
                        fields.setdefault(symbol, {})[member["name"]] = ty
                        roots.add(symbol)
            if (len(roots), len(owning)) == before:
                break
        for cls in self.mod.classes:
            cls.shared = cls.symbol in owning
        # Private structs are traversed only when reachable from an exported
        # value. They never become native Python types or appear in stubs.
        pending = list(self.class_ids)
        visited = set()
        while pending:
            symbol = pending.pop()
            if symbol in visited:
                continue
            visited.add(symbol)
            if symbol in self.class_ids:
                references = self.mod.classes[self.class_ids[symbol]].references
            else:
                references = self.mod.types[self.resolve(symbol)].references
            for name, ty in fields.get(symbol, {}).items():
                if re.search(r"\bpy\.Buffer\b", ty):
                    raise FibrinError(
                        f"cannot retain {symbol}.{name}: py.Buffer is a temporary view"
                    )
                try:
                    index = self.resolve(ty)
                except FibrinError as exc:
                    raise FibrinError(f"cannot retain {symbol}.{name}: {exc}") from exc
                references.append(TracedField(name, index))
                for candidate in re.findall(r"(?:\w+\.)*\w+", ty):
                    if self.local(candidate) in self.private_types:
                        pending.append(self.local(candidate))
        # Unlike the success branch of a Result, its error is normally only
        # formatted as an exception. Resolve it for retention if it owns handles.
        for t in self.mod.types:
            if t.kind == "Result" and any(
                self.local(name) in roots for name in re.findall(r"(?:\w+\.)*\w+", t.failure)
            ):
                t.children.append(self.resolve(t.failure))
        # Both branches can refer to types declared later in the module.
        # Check their names against the already-computed transitive closure.
        for t in self.mod.types:
            t.traced = any(
                self.local(name) in roots and name != "py.Buffer"
                for name in re.findall(r"(?:\w+\.)*\w+", t.blood)
            )
            t.fallible = t.kind == "Result" or any(self.mod.types[i].fallible for i in t.children)

    def add_function(self, item: dict, doc: str, opts: dict) -> None:
        validate_options(
            opts,
            "nogil asyncio kw_only init constructor staticmethod classmethod show_error borrow nd overload",
            "signature error out like shape rank",
            "getter setter",
        )
        path = item["name"].removeprefix(self.mod.namespace + ".").split(".")
        owner = self.class_ids.get(path[0], -1) if len(path) == 2 else -1
        if len(path) > 1 and (
            owner == -1 or self.mod.classes[owner].kind not in ("class", "union")
        ):
            if opts.get("marked"):
                raise FibrinError("the method's struct must also be exported")
            return
        name = identifier(opts.get("name", python_name(path[-1])))
        symbol = _symbol(item["name"])
        if item["kind"] == "const":
            validate_options(opts)
            if owner >= 0 and name == "__init__":
                raise FibrinError("__init__ is reserved for the constructor")
            ty = item["sig"].split(":", 1)[-1].strip()
            self.reserve(name, owner)
            self.mod.functions.append(
                Function(
                    symbol,
                    name,
                    "const",
                    [],
                    self.resolve(ty, write=True),
                    owner,
                    doc=doc,
                )
            )
            return
        modes = ["init", "constructor", "staticmethod", "classmethod", "getter", "setter"]
        selected = [mode for mode in modes if opts.get(mode)]
        if len(selected) > 1:
            raise FibrinError(f"conflicting @py options {', '.join(selected)}")
        if owner == -1 and selected and selected != ["init"]:
            raise FibrinError(f"@py({selected[0]}) requires a method on an exported struct")
        if owner >= 0 and opts.get("init"):
            raise FibrinError("@py(init) requires a module-level function")
        sig: Declaration = parse_signature(item["sig"])
        services, providers = resolve_services(
            sig.needs, self.mod.namespace, self.host, self.externs
        )
        if opts.get("nogil") and "py.Python" in sig.needs:
            raise FibrinError("a nogil function cannot require py.Python")
        receiver = ""
        kind = "function"
        if owner != -1:
            cls = self.mod.classes[owner]
            constructor = opts.get("constructor") or (
                cls.kind == "class" and path[-1] in ("new", "__new__") and not selected
            )
            if constructor:
                if cls.kind == "union":
                    raise FibrinError("construct an enum through one of its variants")
                if "name" in opts:
                    raise FibrinError("rename the class to change the constructor name")
                if self.local(sig.result) != cls.symbol and not self.local(sig.result).startswith(
                    f"Result<{cls.symbol},"
                ):
                    raise FibrinError(f"constructor must return {cls.symbol}")
                kind, name = "constructor", "__init__"
            elif opts.get("classmethod"):
                if not sig.params or sig.params[0].ty != "py.Object" or sig.params[0].mode:
                    raise FibrinError("a classmethod needs a first parameter of type py.Object")
                sig.params.pop(0)
                kind, receiver = "classmethod", "class"
            elif (
                not opts.get("staticmethod")
                and sig.params
                and self.local(sig.params[0].ty) == cls.symbol
            ):
                first = sig.params.pop(0)
                receiver = first.mode or "read"
                if receiver == "move":
                    raise FibrinError("an instance receiver cannot be moved")
                if receiver == "mut" and cls.frozen:
                    raise FibrinError("a frozen class cannot have a mut receiver")
                kind = "method"
                for attr, mode in (("getter", "get"), ("setter", "set")):
                    if not opts.get(attr):
                        continue
                    if (mode == "get" and sig.params) or (
                        mode == "set"
                        and (len(sig.params) != 1 or sig.result != "()" or receiver != "mut")
                    ):
                        raise FibrinError(f"invalid {attr} signature")
                    kind = mode
                    name = identifier(
                        opts[attr] if isinstance(opts[attr], str) else name.removeprefix(mode + "_")
                    )
            else:
                kind = "static"
            if kind != "constructor" and name == "__init__":
                raise FibrinError(
                    f"use {cls.symbol}.new or @py(constructor) to construct a native instance"
                )
        elif opts.get("init"):
            if self.init or sig.params or sig.result != "()":
                raise FibrinError("expected one zero-argument @py(init) function returning ()")
            self.init, kind = True, "init"
        if opts.get("asyncio") and (
            kind not in ("function", "method", "static", "classmethod") or name.startswith("__")
        ):
            raise FibrinError("asyncio requires a regular function or method")
        if (opts.get("getter") or opts.get("setter")) and kind not in ("get", "set"):
            raise FibrinError("a property needs an instance receiver")
        if opts.get("overload") and (kind != "function" or not opts.get("borrow")):
            raise FibrinError("overload requires a borrowed module function")
        if ("shape" in opts or "rank" in opts) and not opts.get("borrow"):
            raise FibrinError("shape and rank require @py(borrow)")
        args = self.parameters(sig.params, opts)
        result = self.resolve(sig.result, write=True)
        output_like = -1
        if opts.get("borrow"):
            if kind not in ("function", "static") or opts.get("asyncio") or sig.needs:
                raise FibrinError(
                    "borrow requires a synchronous, service-free function or static method"
                )
            if not any(p.view for p in args):
                raise FibrinError("borrow requires at least one numeric slice")
            if shape := _shape(opts):
                key = next(p for p in args if p.view)
                key.shape = shape
                key.layout = key.layout or "nd"
            value = self.mod.types[result]
            if value.kind == "Result":
                value = self.mod.types[value.children[0]]
            if value.kind not in _KERNEL_SCALARS | {"()"}:
                raise FibrinError("borrow requires a scalar or unit result")
            if "out" in opts:
                output_like = next(
                    (
                        i
                        for i, arg in enumerate(args[:-1])
                        if arg.name == opts["like"] and arg.view and arg.mode != "mut"
                    ),
                    -1,
                )
                if value.kind != "()" or output_like < 0:
                    raise FibrinError(
                        "out requires a unit result and like must name a read-only input slice"
                    )
                if args[output_like].layout and not args[-1].layout:
                    args[-1].layout = "nd"
        failures = self.resolve_failures(sig.failures, opts.get("show_error", False))
        error = identifier(opts["error"], "exception name") if "error" in opts else ""
        if self.mod.rich_errors:
            _check_message_constructor(error)
        if (
            error
            and not _is_builtin_error(error)
            and not any(e.name == error for e in self.mod.exceptions)
        ):
            self.add_exception(error)
        fn = Function(
            symbol,
            name,
            kind,
            args,
            result,
            owner=owner,
            receiver=receiver,
            failures=failures,
            error=error,
            doc=doc,
            nogil=opts.get("nogil", False),
            asyncio=opts.get("asyncio", False),
            show_error=opts.get("show_error", False),
            borrow=opts.get("borrow", False),
            output_like=output_like,
            services=services,
            providers=providers,
            overload=opts.get("overload", False),
        )
        if kind in ("get", "set"):
            self.add_property(fn)
        else:
            if fn.overload:
                group = self.overloads.setdefault(name, [])
                if group:
                    _check_overload(self.mod, group, fn)
                else:
                    self.reserve(name, owner)
                    fn.overloads = group
                group.append(len(self.mod.functions))
            elif kind != "init":
                self.reserve(name, owner)
            self.mod.functions.append(fn)

    def resolve_failures(self, raw: list[str], show: bool) -> list[str]:
        failures = [self.failure(e) for e in raw]
        blood = set(failures) - {"py.Error"}
        if show and (not blood or (not self.mod.rich_errors and len(failures) != 1)):
            raise FibrinError("show_error needs one Blood failure type implementing std.Show")
        if len(failures) < 2:
            return failures
        if not self.mod.rich_errors:
            unmapped = blood - {e.symbol for e in self.mod.exceptions}
            if unmapped and "py.Error" in failures:
                types = ", ".join(sorted(unmapped))
                raise FibrinError(
                    f'mark {types} with @py(exception="Exception") or handle it in Blood '
                    "to propagate py.Error unchanged"
                )
            return failures

        # A wildcard can consume opaque errors only if no Python exception
        # needs propagating and no individual Show implementation is needed.
        opaque = blood - _STANDARD_FAILURES.keys() - self.declarations.keys()
        if opaque and ("py.Error" in failures or show):
            names = ", ".join(sorted(opaque))
            reason = "propagate py.Error unchanged" if "py.Error" in failures else "use std.Show"
            raise FibrinError(
                f"cannot distinguish {names} in a mixed failure list. Handle it in Blood "
                f"or translate it to a local struct or enum to {reason}"
            )
        for symbol in sorted(blood - opaque):
            self.add_failure_shape(symbol)
        return failures

    def add_failure_shape(self, symbol: str) -> None:
        if any(shape.symbol == symbol for shape in self.mod.failure_shapes):
            return
        shape = FailureShape(symbol)
        if symbol in _STANDARD_FAILURES:
            shape.fields = _STANDARD_FAILURES[symbol]
        else:
            item = self.declarations[symbol]
            members = item.get("member_docs", [])
            if item["kind"] == "struct":
                shape.fields = [part["name"] for part in members]
            else:
                shape.variants = [_variant_shape(member)[0] for member in members]
        self.mod.failure_shapes.append(shape)

    def load(self, items: list[dict[str, Any]]) -> Module:
        self.declarations = {
            item["name"].split(".")[-1]: item
            for item in items
            if item["kind"] in ("struct", "enum")
        }
        pending = []
        for item in items:
            if item.get("private"):
                continue
            try:
                doc, opts = directives(item.get("doc", ""))
                if opts.get("skip"):
                    validate_options(opts)
                    continue
                if self.explicit and not opts.get("marked"):
                    continue
                if item["kind"] in ("struct", "enum"):
                    self.add_type(item, doc, opts)
                pending.append((item, doc, opts))
            except FibrinError as e:
                raise FibrinError(f"{item['name']}: {e}") from e
        for item, _, _ in pending:
            if item["kind"] == "enum":
                try:
                    self.variants(item)
                except FibrinError as e:
                    raise FibrinError(f"{item['name']}: {e}") from e
        for field_pass in (False, True):
            for item, doc, opts in pending:
                try:
                    if field_pass and item["kind"] == "struct":
                        self.fields(item)
                    elif not field_pass and item["kind"] in ("fn", "const"):
                        self.add_function(item, doc, opts)
                except FibrinError as e:
                    raise FibrinError(f"{item['name']}: {e}") from e
        for owner, cls in enumerate(self.mod.classes):
            if cls.record:
                self.record_methods(owner, cls)
        for (_, name), modes in self.properties.items():
            if "get" not in modes:
                raise FibrinError(f"setter {name!r} needs a getter")
        structs = {}
        for symbol, item in self.declarations.items():
            members = item.get("member_docs", [])
            if item["kind"] == "struct":
                structs[symbol] = members
                if symbol not in self.class_ids:
                    self.private_types[symbol] = []
            elif symbol not in self.class_ids:
                variants: list[HiddenVariant] = []
                fields = []
                for member in members:
                    shape, args = _variant_shape(member)
                    variants.append(shape)
                    for key, ty in zip(shape.members, args, strict=True):
                        fields.append({"name": f"{member['name']}.{key}", "ty": ty})
                structs[symbol] = fields
                self.private_types[symbol] = variants
        for name, group in self.overloads.items():
            if len(group) < 2:
                raise FibrinError(f"{name} needs at least two @py(overload) implementations")
        self.trace_fields(structs)
        if not (self.mod.functions or self.mod.classes or self.mod.exceptions):
            raise FibrinError(f"no public bindings found in namespace {self.mod.namespace}")
        return self.mod

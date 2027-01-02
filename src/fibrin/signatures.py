"""Read Blood's published signatures and Python's signature syntax.

Blood is the source parser. This module sees only the compiler's public
interface and documentation, never a function body.
"""

from __future__ import annotations

import ast
import inspect
import json
import keyword
import math
import re
from dataclasses import dataclass

from .errors import FibrinError

IDENT = re.compile(r"[a-zA-Z_]\w*\Z", re.ASCII)
MISSING = inspect.Parameter.empty


def identifier(name: str, label: str = "Python name") -> str:
    if not isinstance(name, str) or not IDENT.fullmatch(name) or keyword.iskeyword(name):
        raise FibrinError(f"invalid {label} {name!r}, expected a Python identifier")
    return name


def python_name(name: str) -> str:
    name = name.removeprefix("r#")
    return identifier(name + "_" if keyword.iskeyword(name) else name)


def split_top(text: str, delimiter: str = ",") -> list[str]:
    """Split outside generic arguments, quoted defaults and nested types."""
    parts: list[str] = []
    close: list[str] = []
    quote = ""
    escaped = False
    start = 0
    pairs = {"<": ">", "(": ")", "[": "]", "{": "}"}
    for i, char in enumerate(text):
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = ""
        elif char in ("'", '"'):
            quote = char
        elif char in pairs:
            close.append(pairs[char])
        elif close and char == close[-1]:
            close.pop()
        elif char == delimiter and not close:
            parts.append(text[start:i].strip())
            start = i + 1
            if delimiter == ")":
                # Only the parameters are types and defaults. A trailing
                # contract can contain comparisons such as x < 12.
                break
    if quote or close:
        raise FibrinError(f"unbalanced type or default in {text!r}")
    if tail := text[start:].strip():
        parts.append(tail)
    if delimiter != ")" and any(not part for part in parts):
        raise FibrinError(f"empty item in {text!r}")
    return parts


def _directive_item(source: str) -> tuple[str, bool | str]:
    """Parse one option, allowing flags on either side of a named option."""
    if IDENT.fullmatch(source):
        return source, True
    name, sep, value = source.partition("=")
    name = name.strip()
    if not sep or not IDENT.fullmatch(name):
        raise ValueError
    value = value.strip()
    if value in ("true", "false"):
        return name, value == "true"
    literal = ast.literal_eval(value)
    if name == "rank" and type(literal) is int:
        return name, str(literal)
    if type(literal) not in (str, bool):
        raise ValueError
    return name, literal


def directives(doc: str) -> tuple[str, dict]:
    """Read /// @py(nogil, name="...") without executing user text."""
    lines = []
    options: dict = {}
    for line in doc.splitlines():
        if not re.match(r"^\s*@py(?:\s*\(|\s*$)", line):
            lines.append(line)
            continue
        line = line.strip()
        try:
            match = re.fullmatch(r"@py(?:\s*\((.*)\))?", line)
            if match is None:
                raise ValueError
            options["marked"] = True
            for item in split_top(match[1] or ""):
                key, value = _directive_item(item)
                if key in options:
                    raise FibrinError(f"repeated @py option {key!r}")
                options[key] = value
        except (SyntaxError, ValueError) as exc:
            raise FibrinError(
                f'invalid directive {line!r}. Use @py(nogil, name="my_name")'
            ) from exc
    return "\n".join(lines).strip(), options


def validate_options(options: dict, flags: str = "", strings: str = "", both: str = "") -> None:
    flag_keys = {"marked", "skip", *flags.split()}
    string_keys = {"name", *strings.split()}
    for key, value in options.items():
        if key in both.split():
            if isinstance(value, str) and not value:
                raise FibrinError(f"@py({key}=...) needs a nonempty name")
            continue
        if key in flag_keys:
            if type(value) is not bool:
                raise FibrinError(f"@py({key}) must be a flag")
        elif key in string_keys:
            if not isinstance(value, str):
                raise FibrinError(f"@py({key}=...) needs a string")
        else:
            raise FibrinError(f"unknown @py option {key!r}")


@dataclass
class RawParam:
    name: str
    ty: str
    mode: str = ""
    default: str = ""


@dataclass
class Declaration:
    params: list[RawParam]
    result: str
    needs: list[str]
    failures: list[str]
    has_precondition: bool


def parse_signature(sig: str) -> Declaration:
    head = re.match(r"(?:pub )?fn ([\w.#]+)(?:\s*)\(", sig)
    if not head:
        raise FibrinError("expected a non-generic function. Use @py(skip) for Blood-only helpers")
    # The closing parenthesis is at depth zero relative to the input list.
    parts = split_top(sig[head.end() :], ")")
    if (
        len(parts) not in (1, 2)
        or not parts
        or (len(parts) == 1 and not sig.rstrip().endswith(")"))
    ):
        raise FibrinError(f"invalid function signature {sig!r}")
    params = []
    for param in split_top(parts[0]):
        lhs, sep, rhs = param.partition(":")
        if not sep:
            raise FibrinError(f"invalid parameter {param!r}")
        lhs_parts = lhs.strip().split()
        if not lhs_parts:
            raise FibrinError(f"missing parameter name in {param!r}")
        mode = " ".join(lhs_parts[:-1])
        if mode not in ("", "mut", "move"):
            raise FibrinError(f"unsupported argument modifier {mode!r}")
        ty, _, default = rhs.partition("=")
        params.append(RawParam(python_name(lhs_parts[-1]), ty.strip(), mode, default.strip()))
    tail = parts[1] if len(parts) > 1 else ""
    # A postcondition can itself contain a string such as "requires".
    tail = re.sub(r""" "(?:\\.|[^"\\])*" | '(?:\\.|[^'\\])*' """, "", tail, flags=re.X)
    has_precondition = re.search(r"\brequires\b", tail) is not None
    tail = re.split(r"\b(?:requires|ensures)\b", tail, maxsplit=1)[0].strip()
    result = re.split(r"\b(?:needs|fails|from)\b", tail, maxsplit=1)[0].strip()
    if result and not result.startswith("->"):
        raise FibrinError(f"unsupported result in {sig!r}")

    def row(kind: str) -> list[str]:
        m = re.search(r"\b" + kind + r"\s*\{([^}]*)\}", tail)
        return split_top(m.group(1)) if m else []

    return Declaration(
        params,
        result.removeprefix("->").strip() or "()",
        row("needs"),
        row("fails"),
        has_precondition,
    )


def default_value(source: str) -> object:
    if not source:
        return MISSING
    source = re.sub(r"^\.Some\((.*)\)$", r"\1", source)
    known = {".None": None, "Option.None": None, "true": True, "false": False}
    if source in known:
        return known[source]
    source = re.sub(r"(?<=\d)(?:[iu](?:8|16|32|64)|f(?:32|64))$", "", source)
    try:
        value = ast.literal_eval(source)
    except (SyntaxError, ValueError):
        # Arbitrary Blood expressions stay in Blood. The stub records that a
        # default exists without executing the expression during a build.
        return Ellipsis
    if isinstance(value, str):
        return value.replace("$$", "$")
    return value if type(value) in (int, float, bool, list, tuple) else Ellipsis


def blood_literal(value: object, ty: str) -> str:
    if ty.startswith("Option<") and ty.endswith(">"):
        if value is None:
            return ".None"
        return f".Some({blood_literal(value, ty[7:-1])})"
    if type(value) is bool and ty == "bool":
        return "true" if value else "false"
    if type(value) is str and ty == "str":
        if any(ord(c) < 32 and c not in "\r\n\t" for c in value):
            raise FibrinError("use a Blood default for strings with control characters")
        return json.dumps(value, ensure_ascii=False).replace("$", "$$")
    if type(value) is int and re.fullmatch("[iu](8|16|32|64)", ty):
        bits = int(ty[1:])
        low = -(1 << (bits - 1)) if ty[0] == "i" else 0
        if not low <= value < low + (1 << bits):
            raise FibrinError(f"default {value} is outside the {ty} range")
        return str(value)
    if (
        isinstance(value, (float, int))
        and not isinstance(value, bool)
        and ty in ("f32", "f64")
        and math.isfinite(float(value))
    ):
        return repr(float(value))
    raise FibrinError(f"default {value!r} cannot be used for {ty}. Specify the default in Blood")


def python_signature(source: str) -> list[inspect.Parameter]:
    """Let Python validate separators and keyword-only arguments. Never eval."""
    try:
        module = ast.parse(f"def _{source}:\n    pass")
        if len(module.body) != 1 or not isinstance(module.body[0], ast.FunctionDef):
            raise ValueError
        fn = module.body[0]
        if (
            fn.name != "_"
            or fn.returns
            or len(fn.body) != 1
            or not isinstance(fn.body[0], ast.Pass)
        ):
            raise ValueError
        a = fn.args
        P = inspect.Parameter
        params: list[inspect.Parameter] = []

        def add(
            arg: ast.arg, kind: inspect._ParameterKind, default: ast.expr | None = None
        ) -> None:
            if arg.annotation:
                raise FibrinError("parameter types are already declared in Blood")
            value = MISSING if default is None else ast.literal_eval(default)
            params.append(P(identifier(arg.arg), kind, default=value))

        pos = a.posonlyargs + a.args
        defaults = [None] * (len(pos) - len(a.defaults)) + list(a.defaults)
        for i, arg in enumerate(pos):
            add(
                arg,
                P.POSITIONAL_ONLY if i < len(a.posonlyargs) else P.POSITIONAL_OR_KEYWORD,
                defaults[i],
            )
        if a.vararg:
            add(a.vararg, P.VAR_POSITIONAL)
        for arg, default in zip(a.kwonlyargs, a.kw_defaults, strict=True):
            add(arg, P.KEYWORD_ONLY, default)
        if a.kwarg:
            add(a.kwarg, P.VAR_KEYWORD)
        inspect.Signature(params)
        return params
    except (SyntaxError, ValueError, TypeError) as exc:
        raise FibrinError(f"invalid @py signature {source!r}") from exc

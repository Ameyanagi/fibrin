"""Compare two Fibrin API documents without importing either extension."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

from .contracts import KINDS, SCHEMA
from .errors import FibrinError


def _mapping(value: object) -> dict:
    if not isinstance(value, dict):
        raise ValueError("expected an object")
    return value


def _unique(pairs: list[tuple[str, object]]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate object key")
    return result


def _strings(items: object) -> bool:
    return isinstance(items, list) and all(isinstance(item, str) for item in items)


def _value(spec: object) -> None:
    entry = _mapping(spec)
    if not isinstance(entry["type"], str):
        raise ValueError("invalid Python type")
    if "buffer" not in entry:
        return
    buffer = _mapping(entry["buffer"])
    if (
        not isinstance(buffer["dtype"], str)
        or buffer["storage"] not in ("borrow", "copy", "allocate")
        or buffer["layout"] not in ("strided", "C")
        or type(buffer["writable"]) is not bool
        or type(buffer["aligned"]) is not bool
        or type(buffer["native_endian"]) is not bool
    ):
        raise ValueError("invalid buffer contract")
    shape = buffer["shape"]
    if shape is not None and (
        not isinstance(shape, list)
        or any(n is not None and (type(n) is not int or n < 0) for n in shape)
    ):
        raise ValueError("invalid buffer shape")


def _validate(data: dict) -> None:
    if data.get("schema") != SCHEMA:
        raise ValueError(f"expected schema {SCHEMA}")
    if (
        not isinstance(data["module"], str)
        or not data["module"]
        or not isinstance(data["version"], str)
    ):
        raise ValueError("missing module name")
    for group in ("functions", "classes", "exceptions", "constants", "verification"):
        _mapping(data[group])
    for constant in data["constants"].values():
        _value(constant)
    for group in ("classes", "exceptions"):
        for entry in data[group].values():
            fields = _mapping(_mapping(entry)["fields"])
            for field in fields.values():
                _value(field)
            if group == "classes":
                if not _strings(entry["members"]):
                    raise ValueError("invalid class members")
            elif not isinstance(entry["base"], str):
                raise ValueError("invalid exception base")
    for name, variants in data["functions"].items():
        if not isinstance(variants, list) or not variants:
            raise ValueError(f"expected signatures for {name}")
        seen = set()
        for s in variants:
            dtype = _mapping(s)["dispatch"]
            if (
                (dtype is not None and not isinstance(dtype, str))
                or dtype in seen
                or (dtype is None and len(variants) > 1)
            ):
                raise ValueError(f"invalid overloads for {name}")
            seen.add(dtype)
            _value(s["returns"])
            if (
                not isinstance(s["parameters"], list)
                or not _strings(s["raises"])
                or not isinstance(s["kind"], str)
                or any(type(s[k]) is not bool for k in ("async", "nogil", "mutates_receiver"))
            ):
                raise ValueError(f"invalid signature for {name}")
            parameters: set[str] = set()
            for p in s["parameters"]:
                _value(p)
                if (
                    not isinstance(p["name"], str)
                    or p["name"] in parameters
                    or p["kind"] not in KINDS.values()
                    or type(p["required"]) is not bool
                    or (p["default"] is not None and not isinstance(p["default"], str))
                ):
                    raise ValueError(f"invalid parameter in {name}")
                parameters.add(p["name"])
    for name, value in data["verification"].items():
        if _mapping(value)["mode"] not in ("direct", "reference", "stateful", "skipped"):
            raise ValueError(f"invalid verification mode for {name}")
    if not _strings(data["review"]):
        raise ValueError("invalid review notes")


def read(path: Path) -> dict:
    try:
        data = _mapping(json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique))
        _validate(data)
        return data
    except (KeyError, TypeError, ValueError, RecursionError) as exc:
        raise FibrinError(f"invalid API snapshot {path}: {exc}") from exc


def new_skips(old: dict, new: dict) -> dict[str, str]:
    before = old["verification"]
    return {
        name: info.get("reason", "no comparison")
        for name, info in sorted(new["verification"].items())
        if info["mode"] == "skipped" and before.get(name, {}).get("mode") != "skipped"
    }


def check_coverage(path: Path, current: dict) -> None:
    old = read(path)
    if old["module"] != current["module"]:
        raise FibrinError(f"coverage baseline is for {old['module']}, expected {current['module']}")
    if skipped := new_skips(old, current):
        details = "\n".join(f"  {name} ({reason})" for name, reason in skipped.items())
        raise FibrinError(f"newly skipped bindings\n{details}")


@dataclass(frozen=True)
class Change:
    level: str
    target: str
    message: str


def _keys(a: dict, b: dict, kind: str, prefix: str = "") -> Iterator[Change]:
    for name in sorted(a.keys() - b.keys()):
        yield Change("breaking", prefix + name, f"removed {kind}")
    for name in sorted(b.keys() - a.keys()):
        yield Change("compatible", prefix + name, f"added {kind}")


def _buffer(target: str, old: dict, new: dict) -> Iterator[Change]:
    for key in ("dtype", "storage", "writable", "aligned", "native_endian", "layout", "like"):
        a, b = old.get(key), new.get(key)
        if a == b:
            continue
        relaxed = (key == "layout" and b == "strided") or (
            key in ("aligned", "native_endian") and not b
        )
        if key == "writable":
            message = "now requires writable storage" if b else "no longer writes in place"
        else:
            message = f"buffer {key} changed from {a} to {b}"
        yield Change("compatible" if relaxed else "breaking", target, message)
    before, after = old["shape"], new["shape"]
    if before != after:
        relaxed = after is None or (
            before is not None
            and len(after) == len(before)
            and all(y is None or y == x for x, y in zip(before, after, strict=True))
        )
        yield Change(
            "compatible" if relaxed else "breaking",
            target,
            f"buffer shape changed from {before} to {after}",
        )


def _integer_domain(native: str) -> tuple[int, int] | None:
    if not re.fullmatch(r"[iu](?:8|16|32|64)", native):
        return None
    bits = int(native[1:])
    return (0, 2**bits - 1) if native[0] == "u" else (-(2 ** (bits - 1)), 2 ** (bits - 1) - 1)


def _integer_widened(left: str, right: str) -> bool:
    before, after = _integer_domain(left), _integer_domain(right)
    return bool(before and after and after[0] <= before[0] and after[1] >= before[1])


def _parameter(target: str, a: dict, b: dict) -> Iterator[Change]:
    if a["kind"] != b["kind"]:
        widened = b["kind"] == "positional-or-keyword" and a["kind"] in (
            "keyword-only",
            "positional-only",
        )
        yield Change(
            "compatible" if widened else "breaking",
            target,
            f"changed from {a['kind']} to {b['kind']}",
        )
    if a["required"] != b["required"]:
        yield Change(
            "breaking" if b["required"] else "compatible",
            target,
            "now required" if b["required"] else "now optional",
        )
    elif a["default"] != b["default"]:
        yield Change("breaking", target, f"default changed from {a['default']} to {b['default']}")
    if "buffer" in a and "buffer" in b:
        yield from _buffer(target, a["buffer"], b["buffer"])
    elif a.get("type") != b.get("type") or a.get("native") != b.get("native"):
        left, right = str(a.get("native")), str(b.get("native"))
        yield Change(
            "compatible" if _integer_widened(left, right) else "breaking",
            target,
            f"argument type changed from {left} to {right}",
        )


def _signature(target: str, a: dict, b: dict) -> Iterator[Change]:
    for key, label in [
        ("kind", "call convention"),
        ("async", "async behavior"),
        ("mutates_receiver", "receiver mutation"),
    ]:
        if a.get(key) != b.get(key):
            yield Change("breaking", target, f"changed {label}")
    if a.get("nogil") != b.get("nogil"):
        yield Change("review", target, "changed GIL policy")
    if a["returns"] != b["returns"]:
        if a["returns"].get("out_identity") and not b["returns"].get("out_identity"):
            yield Change("breaking", target, "lost the out= identity guarantee")
        else:
            yield Change(
                "breaking", target, f"return changed from {a['returns']} to {b['returns']}"
            )
    if a["raises"] != b["raises"]:
        yield Change(
            "breaking", target, f"declared exceptions changed from {a['raises']} to {b['raises']}"
        )
    new = {p["name"]: (i, p) for i, p in enumerate(b["parameters"])}
    for i, p in enumerate(a["parameters"]):
        name = p["name"]
        where = f"{target}.{name}"
        # Positional-only names are not part of the keyword calling convention.
        # Match those slots by position, including when both names change.
        if p["kind"] == "positional-only" and i < len(b["parameters"]):
            candidate = b["parameters"][i]
            if candidate["kind"].startswith("positional"):
                name = candidate["name"]
        elif p["kind"].startswith("var-"):
            name = next((key for key, (_, q) in new.items() if q["kind"] == p["kind"]), name)
        match = new.pop(name, None)
        if match is None:
            yield Change("breaking", where, "removed or renamed parameter")
            continue
        index, other = match
        if p["name"] != name:
            yield Change("compatible", where, f"parameter renamed to {name}")
        if p["kind"] in ("positional-or-keyword", "var-positional") and index != i:
            yield Change("breaking", where, "changed positional argument order")
        yield from _parameter(where, p, other)
    kwargs = next((p for p in a["parameters"] if p["kind"] == "var-keyword"), None)
    for name, (_, extra) in sorted(new.items()):
        where = f"{target}.{name}"
        if extra["required"]:
            yield Change("breaking", where, "added required parameter")
            continue
        if kwargs and extra["kind"] in ("positional-or-keyword", "keyword-only"):
            # The old call already accepted this name. Compare the value type,
            # not the Map used to collect the keywords on the Blood side.
            left = str(kwargs.get("native", kwargs["type"]))
            if mapping := re.fullmatch(r"Map<str,\s*(.+)>", left):
                left = mapping[1]
            right = str(extra.get("native", extra["type"]))
            if right not in (left, "py.Object") and not _integer_widened(left, right):
                yield Change(
                    "breaking",
                    where,
                    f"added parameter narrows **{kwargs['name']} values from {left} to {right}",
                )
                continue
        yield Change("compatible", where, "added optional parameter")


def _selector(signature: dict) -> str | None:
    # Promoting a single existing kernel to an overload preserves its callers.
    if signature["dispatch"]:
        return str(signature["dispatch"])
    for p in signature["parameters"]:
        if p.get("buffer", {}).get("storage") == "borrow":
            return str(p["buffer"]["dtype"])
    return None


def _functions(name: str, old: list[dict], new: list[dict]) -> Iterator[Change]:
    if len(old) == len(new) == 1:
        yield from _signature(name, old[0], new[0])
        return
    variants = {_selector(s): s for s in new}
    for before in old:
        dtype = _selector(before)
        target = f"{name}[{dtype}]" if dtype else name
        if dtype not in variants:
            yield Change("breaking", target, "removed dtype overload")
        else:
            yield from _signature(target, before, variants.pop(dtype))
    for dtype in variants:
        yield Change("compatible", f"{name}[{dtype}]", "added dtype overload")


def _type(name: str, old: dict, new: dict) -> Iterator[Change]:
    for key in ("kind", "base", "record", "ordered", "frozen", "subclassable", "dynamic"):
        if old.get(key) == new.get(key):
            continue
        broader = (key in ("subclassable", "dynamic", "ordered") and new.get(key)) or (
            key == "frozen" and not new.get(key)
        )
        yield Change(
            "compatible" if broader else "breaking",
            name,
            f"{key} changed from {old.get(key)} to {new.get(key)}",
        )
    if "members" in old:
        left, right = old["members"], new["members"]
        yield from _keys(dict.fromkeys(left), dict.fromkeys(right), "enum member", name + ".")
        if left != right[: len(left)] and set(left) <= set(right):
            yield Change("breaking", name, "enum member order changed")
    a, b = old["fields"], new["fields"]
    yield from _keys(a, b, "field", name + ".")
    for key in sorted(a.keys() & b.keys()):
        if a[key] == b[key]:
            continue
        readable = {
            k: v for k, v in b[key].items() if k not in ("writable", "accepts", "setter_raises")
        }
        if (
            not a[key].get("writable")
            and b[key].get("writable")
            and {**readable, "writable": False} == a[key]
        ):
            yield Change("compatible", f"{name}.{key}", "field became writable")
        else:
            yield Change("breaking", f"{name}.{key}", "field type or access changed")


def _changes(old: dict, new: dict) -> Iterator[Change]:
    if old["module"] != new["module"]:
        yield Change("breaking", old["module"], f"module renamed to {new['module']}")
    for key, label in [
        ("functions", "callable"),
        ("classes", "class"),
        ("exceptions", "exception"),
        ("constants", "constant"),
    ]:
        a, b = old[key], new[key]
        yield from _keys(a, b, label)
        for name in sorted(a.keys() & b.keys()):
            if key == "functions":
                yield from _functions(name, a[name], b[name])
            elif key == "constants":
                if a[name] != b[name]:
                    yield Change("breaking", name, "constant type changed")
            else:
                yield from _type(name, a[name], b[name])
    for name, reason in new_skips(old, new).items():
        yield Change("coverage", name, f"newly skipped ({reason})")
    for name, entry in sorted(new["verification"].items()):
        prior = old["verification"].get(name)
        if prior and prior != entry and entry["mode"] != "skipped":
            yield Change(
                "review" if prior["mode"] != "skipped" else "compatible",
                name,
                f"{entry['mode']} verification settings changed"
                if prior["mode"] == entry["mode"]
                else f"verification changed from {prior['mode']} to {entry['mode']}",
            )
    for note in new["review"]:
        yield Change("review", new["module"], note)


def compare(old: dict, new: dict, *, fail_on_new_skips: bool = False) -> dict:
    try:
        changes = list(_changes(old, new))
    except (KeyError, AttributeError, TypeError, ValueError, RecursionError) as exc:
        raise FibrinError(f"invalid API snapshot: {exc}") from exc
    failures = {"breaking", "coverage"} if fail_on_new_skips else {"breaking"}
    return {
        "ok": not any(c.level in failures for c in changes),
        "changes": [asdict(c) for c in changes],
    }


def render(report: dict) -> str:
    if not report["changes"]:
        return "No Python API changes detected."
    return "\n".join(
        f"{c['level'].upper()}  {c['target']}  {c['message']}" for c in report["changes"]
    )

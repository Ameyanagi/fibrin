"""Data-only verification settings. Loading a project never imports its tests."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .errors import FibrinError
from .paths import contained
from .signatures import identifier


@dataclass(frozen=True)
class Verification:
    name: str
    reference: str
    bounds: dict[str, tuple[int, int]]

    def source(self, root: Path) -> Path:
        return contained(root, Path(self.reference.rsplit(":", 1)[0]))

    @property
    def symbol(self) -> str:
        return self.reference.rsplit(":", 1)[1]


def settings(root: Path, table: object) -> tuple[Verification, ...]:
    if not isinstance(table, dict):
        raise FibrinError("[tool.fibrin.verify] must be a table")
    result = []
    for name, entry in table.items():
        identifier(name, "verification target")
        label = f"[tool.fibrin.verify.{name}]"
        if not isinstance(entry, dict):
            raise FibrinError(f"{label} must be a table")
        unknown = set(entry) - {"reference", "bounds"}
        if unknown:
            raise FibrinError(f"unknown {label} setting {min(unknown)!r}")
        ref = entry.get("reference")
        if not isinstance(ref, str) or ref.count(":") != 1 or not ref.split(":")[0].endswith(".py"):
            raise FibrinError(f'{label} needs reference = "path/to/file.py:function"')
        raw = entry.get("bounds", {})
        if not isinstance(raw, dict):
            raise FibrinError(f"{label}.bounds must be a table")
        bounds = {}
        for key, pair in raw.items():
            identifier(key, "bounded parameter")
            if not (
                isinstance(pair, list)
                and len(pair) == 2
                and all(type(x) is int for x in pair)
                and pair[0] <= pair[1]
            ):
                raise FibrinError(f"{label}.bounds.{key} needs inclusive integers [min, max]")
            bounds[key] = (pair[0], pair[1])
        config = Verification(name, ref, bounds)
        identifier(config.symbol, "reference function")
        config.source(root)
        result.append(config)
    return tuple(result)

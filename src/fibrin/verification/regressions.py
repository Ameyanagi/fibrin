"""Save minimized cases as data and replay them before new generated cases."""

from __future__ import annotations

import json
from pathlib import Path

from ..errors import FibrinError
from ..paths import contained
from .cases import Replay, decode


class Mismatch(FibrinError):
    def __init__(self, kind: str, call: str, issue: str, token: str):
        self.token = token
        self.call = call
        super().__init__(
            f"{kind} mismatch in {call}\n{issue}\nReplay with fibrin verify --replay {token}"
        )

    def save(self, path: Path) -> None:
        data = {"format": "fibrin-case-v1", "call": self.call[:2048], "replay": self.token}
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as stream:
            json.dump(data, stream, indent=2)
            stream.write("\n")


def case_path(root: Path, name: str) -> Path:
    path = Path(name)
    if path.is_absolute() and path.is_relative_to(root):
        path = path.relative_to(root)
    if path.suffix != ".json":
        raise FibrinError("expected a regression file ending in .json")
    return contained(root, path)


def load(path: Path) -> Replay:
    try:
        if not path.is_file() or path.stat().st_size > 65536:
            raise ValueError
        data = json.loads(path.read_text(encoding="utf-8"))
        if not (
            isinstance(data, dict)
            and data.get("format") == "fibrin-case-v1"
            and isinstance(data.get("replay"), str)
        ):
            raise ValueError
        return decode(data["replay"])
    except (ValueError, RecursionError, FibrinError) as exc:
        raise FibrinError(f"invalid Fibrin regression file {path}") from exc


def saved_cases(root: Path, selected: list[str]) -> list[Replay]:
    folder = contained(root, Path("tests/fibrin"))
    result = []
    for path in sorted(folder.glob("*.json")):
        case = load(contained(root, path.relative_to(root)))
        if not selected or case.name in selected:
            result.append(case)
    return result

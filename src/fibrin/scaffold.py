"""Create small, runnable projects without overwriting existing code."""

from __future__ import annotations

import json
import re
import tomllib
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path

from packaging.utils import InvalidName, canonicalize_name

from . import __version__
from .errors import FibrinError
from .paths import contained
from .project import TOOLCHAIN
from .signatures import identifier


def build_requirement() -> str:
    """Keep a Git install pinned to its immutable revision, or use the release version."""
    try:
        origin = distribution("fibrin").read_text("direct_url.json")
        revision = json.loads(origin or "{}").get("vcs_info", {}).get("commit_id")
        if isinstance(revision, str) and re.fullmatch(r"[0-9a-f]{40,64}", revision):
            return f"fibrin @ git+https://github.com/Ameyanagi/fibrin.git@{revision}"
    except (PackageNotFoundError, ValueError):
        pass
    return f"fibrin=={__version__}"


@dataclass(frozen=True)
class Scaffold:
    path: Path
    module: str
    files: dict[str, str]

    def write(self) -> Path:
        for filename, text in self.files.items():
            dest = self.path / filename
            dest.parent.mkdir(exist_ok=True, parents=True)
            with dest.open("x", encoding="utf-8") as out:
                out.write(text)
        return self.path


def plan(
    path: Path,
    *,
    name: str | None = None,
    mixed: bool = False,
    init: bool = False,
    native_dir: Path | None = None,
) -> Scaffold:
    path = path.resolve()
    if path.exists() and (not path.is_dir() or not init):
        raise FibrinError(f"{path} already exists. Use 'fibrin init' inside an existing directory")
    config = path / "pyproject.toml"
    if init and config.exists():
        contained(path, Path("pyproject.toml"))
        try:
            metadata = tomllib.loads(config.read_text("utf-8"))
        except (UnicodeError, tomllib.TOMLDecodeError) as exc:
            raise FibrinError(f"{config}: {exc}") from exc
        project = metadata.get("project", {})
        tool, backend = metadata.get("tool", {}), metadata.get("build-system", {})
        if not all(isinstance(t, dict) for t in (project, tool, backend)):
            raise FibrinError(f"invalid project metadata in {config}")
        if "fibrin" in tool or backend.get("build-backend") == "fibrin.backend":
            raise FibrinError(f"already a Fibrin project, refusing to replace {config}")
        host = project.get("name", path.name)
        if not isinstance(host, str):
            raise FibrinError("expected a string for project.name")
        name = name or f"{host}-native"
        dest = contained(path, native_dir or Path("native"))
        if dest == path or dest.resolve() != dest or dest.is_symlink() or dest.exists():
            raise FibrinError(
                f"choose an unused project subdirectory with --native-dir, got {dest}"
            )
        if any(parent.exists() and not parent.is_dir() for parent in dest.parents):
            raise FibrinError(f"expected a directory above {dest}")
        path = dest
    elif native_dir is not None:
        raise FibrinError("--native-dir requires an existing Python project with pyproject.toml")
    name = name or path.name
    try:
        package = identifier(
            canonicalize_name(name, validate=True).replace("-", "_"), "package name"
        )
    except InvalidName as exc:
        raise FibrinError(f"invalid project name {name!r}") from exc
    if package in ("py", "std", "fibrin_gen"):
        raise FibrinError(f"choose a name other than the reserved namespace {package!r}")
    module = f"{package}._native" if mixed else package
    project = f"""[build-system]
requires = ["{build_requirement()}"]
build-backend = "fibrin.backend"

[project]
name = "{name}"
version = "0.1.0"
description = "A native Python extension written in Blood"
readme = "README.md"
requires-python = ">=3.11"

[tool.fibrin]
toolchain = "{TOOLCHAIN}"
"""
    if mixed:
        project += f'module-name = "{module}"\n'
    source = f"""namespace {package}

/// Return the sum of two integers.
pub fn add(a: i64, b: i64) -> i64 {{ a + b }}

test "adding opposites" (seed: u64) {{
    let n = (seed % 1000000).to_i64()
    assert add(n, -n) == 0
}}
"""
    readme = f"""# {name}

This Python module is written in Blood and built with [Fibrin](https://github.com/Ameyanagi/fibrin).

Run \x60fibrin verify --bindings\x60 to compare the Python wrapper with direct Blood
calls and run the Blood and Python tests. In a virtual environment, run
\x60fibrin develop --watch\x60 to rebuild on edits. Start a new Python process to
import the updated extension. Build a release wheel and source archive with
\x60fibrin build --release --sdist\x60.

\x60\x60\x60python
from {package} import add

assert add(19, 23) == 42
\x60\x60\x60
"""
    tests = f"""import unittest

from {package} import add


class AddTests(unittest.TestCase):
    def test_sum(self):
        self.assertEqual(add(19, 23), 42)

    def test_overflow(self):
        with self.assertRaises(OverflowError):
            add(2**63 - 1, 1)
"""
    entries = {
        "pyproject.toml": project,
        "src/lib.blood": source,
        "tests/test_add.py": tests,
    }
    if mixed:
        entries[f"python/{package}/__init__.py"] = (
            'from ._native import add as add\n\n__all__ = ["add"]\n'
        )
    for filename in entries:
        dest = contained(path, Path(filename))
        if dest.exists() or dest.is_symlink():
            raise FibrinError(f"refusing to replace {dest}")
        for parent in dest.parents:
            if parent == path:
                break
            if parent.exists() and not parent.is_dir():
                raise FibrinError(f"expected a directory at {parent}")
    for filename, data in {
        "README.md": readme,
        ".gitignore": ".venv/\n.fibrin/\ndist/\n__pycache__/\n.pytest_cache/\n",
    }.items():
        dest = contained(path, Path(filename))
        if not dest.exists() and not dest.is_symlink():
            entries[filename] = data
    return Scaffold(path, module, entries)


def create(path: Path, *, name: str | None = None, mixed: bool = False, init: bool = False) -> Path:
    return plan(path, name=name, mixed=mixed, init=init).write()

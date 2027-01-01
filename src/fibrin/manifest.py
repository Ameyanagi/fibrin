"""Preserve Blood's package layout when a project selects a manifest."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from .errors import FibrinError
from .paths import contained, files, ignored

if TYPE_CHECKING:
    from .project import Project

# Only paths are needed here. Leave resolution, grants, feature selection
# and the actual manifest validation to the Blood toolchain. In particular
# never treat a .Git subdirectory as a local dependency.
_TOKENS = re.compile(r'"(?:\\.|[^"\\])*"|//[^\n]*|[\w.]+|[^\s,]')


def _paths(manifest: Path, *fields: str) -> dict[str, list[str]]:
    text = manifest.read_text(encoding="utf-8")
    tokens = [s for s in _TOKENS.findall(text) if not s.startswith("//")]
    result: dict[str, list[str]] = {}
    for i, key in enumerate(tokens[:-2]):
        if key not in fields or tokens[i + 1] != ":":
            continue
        start = i + 2
        if tokens[start] == "[":
            try:
                names = tokens[start + 1 : tokens.index("]", start + 1)]
            except ValueError as exc:
                raise FibrinError(f"{manifest}: unterminated {key} list") from exc
        else:
            names = [tokens[start]]
        for name in names:
            try:
                value = json.loads(name)
            except ValueError as exc:
                raise FibrinError(f"{manifest}: expected a quoted path in {key}") from exc
            if key == "src" and value == "":
                continue  # Blood treats an empty source path as the default.
            if not isinstance(value, str) or not value:
                raise FibrinError(f"{manifest}: expected a nonempty path in {key}")
            result.setdefault(key, []).append(value)
    return result


def source_directory(manifest: Path) -> Path:
    """Use the package's own source directory before falling back to its root."""
    options = _paths(manifest, "src")
    if "src" in options:
        return contained(manifest.parent, Path(options["src"][0]))
    src = contained(manifest.parent, Path("src"))
    return src if src.is_dir() else manifest.parent


def _workspace(project: Project, manifest: Path) -> Path | None:
    for directory in manifest.parents:
        path = directory / "workspace.blood"
        if path.is_file():
            return contained(project.root, path.relative_to(project.root))
        if directory == project.root:
            break
    return None


def _members(root: Path, workspace: Path) -> set[Path]:
    members = set()
    for pattern in _paths(workspace, "members").get("members", []):
        contained(workspace.parent, Path(pattern))
        paths: Iterable[Path]
        if "*" in pattern:
            paths = workspace.parent.glob(pattern)
        else:
            paths = iter([workspace.parent / pattern])
        for directory in paths:
            if ignored(directory.relative_to(workspace.parent), source=True):
                continue
            manifest = directory / "package.blood"
            if manifest.is_file():
                members.add(contained(root, manifest.relative_to(root)))
    return members


@dataclass(frozen=True)
class Layout:
    """Paths relative to the Python project, plus files to stage and ship."""

    package: Path = Path(".")
    source: Path = Path("src")
    workspace: Path = Path(".")
    inputs: tuple[Path, ...] = ()

    @classmethod
    def resolve(cls, project: Project) -> Layout:
        selected = project.manifest
        if not selected:
            return cls()
        root = project.root
        workspace = _workspace(project, selected)
        base = workspace.parent if workspace else selected.parent
        members = _members(root, workspace) if workspace else {selected}
        if selected not in members:
            raise FibrinError(f"{selected} is not a member of {workspace}")
        sources = set(members)
        if workspace:
            sources.add(workspace)
        lock = base / "package.lock"
        if lock.is_file():
            sources.add(contained(root, lock.relative_to(root)))
        primary = Path("src")
        for manifest in sorted(members):
            options = _paths(manifest, "src", "c_sources", "include_dirs")
            if manifest == selected:
                primary = Path(options.get("src", ["src"])[0])
                contained(manifest.parent, primary)
            else:
                directory = source_directory(manifest)
                sources.update(files(root, directory, "*.blood", source=True))
            for path in options.get("c_sources", []):
                c_file = contained(manifest.parent, Path(path))
                if c_file.is_file():
                    sources.add(c_file)
                    for header in c_file.parent.glob("*.h"):
                        if header.is_file() and not ignored(Path(header.name), source=True):
                            sources.add(contained(root, header.relative_to(root)))
            for path in options.get("include_dirs", []):
                folder = Path(path)
                if not folder.is_absolute():
                    local = contained(manifest.parent, folder)
                    for pattern in ("*.h", "*.inc"):
                        sources.update(files(root, local, pattern, source=True))
        return cls(
            selected.parent.relative_to(root),
            primary,
            base.relative_to(root),
            tuple(sorted(sources)),
        )

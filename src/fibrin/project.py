"""Project metadata and the boundary between sources and build artifacts."""

from __future__ import annotations

import os
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pyproject_metadata import ConfigurationError, StandardMetadata

from .errors import FibrinError
from .portability import validate_policy
from .signatures import identifier
from .toolchain import Target

TOOLCHAIN = "0.0.28"
IGNORED = {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    ".fibrin",
    "build",
    "dist",
    "__pycache__",
    ".tox",
    ".nox",
    "node_modules",
}


def ignored(path: Path, *, source: bool = False) -> bool:
    if source:
        # A package can legitimately contain build/, dist/ or venv/.
        return any(
            part.startswith(".") or part == "__pycache__" or part.endswith(".egg-info")
            for part in path.parts
        )
    return any(
        part in IGNORED or part.startswith(".") or part.endswith(".egg-info") for part in path.parts
    )


def contained(root: Path, path: Path) -> Path:
    """Reject absolute names, traversal and symlink targets outside the project."""
    if path.is_absolute() or ".." in path.parts or "\\" in str(path):
        raise FibrinError(f"expected a project-relative path, got {path}")
    try:
        actual = (root / path).resolve()
    except (OSError, RuntimeError, ValueError) as exc:
        raise FibrinError(f"invalid project path {path}: {exc}") from exc
    if not actual.is_relative_to(root.resolve()):
        raise FibrinError(f"path leaves the project directory: {path}")
    return root / path


def files(root: Path, directory: Path, pattern: str = "*", *, source: bool = False) -> list[Path]:
    if directory.is_file():
        return [contained(root, directory.relative_to(root))]
    found = []
    if directory.exists():
        for path in sorted(directory.rglob(pattern)):
            relative = path.relative_to(directory)
            if ignored(relative, source=source) or not path.is_file():
                continue
            found.append(contained(root, path.relative_to(root)))
    return found


def _get(table: dict, key: str, default: Any, kind: type) -> Any:
    value = table.get(key, default)
    if not isinstance(value, kind):
        raise FibrinError(f"[tool.fibrin].{key} needs a {kind.__name__} value")
    return value


def _check_metadata_paths(root: Path, data: dict) -> None:
    # pyproject-metadata reads the files while parsing. Check the path before
    # their contents could appear in the generated Python package metadata.
    project = data.get("project")
    if not isinstance(project, dict):
        return
    for field in ("readme", "license"):
        entry = project.get(field)
        if isinstance(entry, dict):
            entry = entry.get("file")
        elif field == "license":
            continue  # A plain license string is a SPDX expression.
        if isinstance(entry, str):
            contained(root, Path(entry))


@dataclass(frozen=True)
class Project:
    root: Path
    metadata: StandardMetadata
    module: str
    namespace: str
    source: Path
    python_source: Path
    toolchain: str = TOOLCHAIN
    explicit: bool = False
    abi3: bool | str | None = None
    manifest: Path | None = None
    include: tuple[str, ...] = ()
    doc: str = ""
    gil_used: bool = False
    compatibility: str = "native"

    @property
    def dist_name(self) -> str:
        return self.metadata.canonical_name.replace("-", "_")

    @property
    def basename(self) -> str:
        return f"{self.dist_name}-{self.metadata.version}"

    @property
    def dist_info(self) -> str:
        return f"{self.basename}.dist-info"

    @property
    def leaf(self) -> str:
        return self.module.split(".")[-1]

    def check_interpreter(self, target: Target) -> None:
        constraint = self.metadata.requires_python
        version = ".".join(map(str, target.version))
        if constraint and not constraint.contains(version, prereleases=True):
            raise FibrinError(
                f"{self.metadata.name} requires Python {constraint}, selected {version}"
            )

    @property
    def module_path(self) -> Path:
        return Path(*self.module.split("."))

    @property
    def sources(self) -> list[Path]:
        paths = [
            p
            for p in files(self.root, self.source, "*.blood", source=self.source != self.root)
            if p.name not in ("package.blood", "workspace.blood")
        ]
        if not paths or not all(p.suffix == ".blood" for p in paths):
            raise FibrinError(f"expected Blood sources in {self.source}")
        return paths

    @property
    def python_files(self) -> list[Path]:
        if self.python_source.resolve() == self.root or self.python_source.is_file():
            raise FibrinError("python-source must be a dedicated subdirectory")
        return [
            p
            for p in files(self.root, self.python_source, source=True)
            if p.suffix not in (".pyc", ".pyo", ".pyd", ".so", ".dylib", ".a", ".o")
        ]

    @classmethod
    def load(cls, path: Path | str = ".") -> Project:
        path = Path(path).resolve()
        if path.is_dir():
            path /= "pyproject.toml"
        root = path.parent
        try:
            data = tomllib.loads(path.read_text(encoding="utf-8"))
            _check_metadata_paths(root, data)
            metadata = StandardMetadata.from_pyproject(data, project_dir=root)
        except (OSError, UnicodeError, tomllib.TOMLDecodeError, ConfigurationError) as exc:
            raise FibrinError(f"{path}: {exc}") from exc
        for license_file in metadata.license_files or []:
            contained(root, license_file)
        if metadata.dynamic or not metadata.version:
            raise FibrinError("Fibrin requires static [project] metadata, including version")
        table = data.get("tool", {}).get("fibrin", {})
        if not isinstance(table, dict):
            raise FibrinError("[tool.fibrin] must be a table")
        unknown = set(table) - {
            "module-name",
            "namespace",
            "source",
            "python-source",
            "explicit",
            "toolchain",
            "abi3",
            "gil-used",
            "compatibility",
            "manifest-path",
            "include",
            "doc",
        }
        if unknown:
            raise FibrinError(f"unknown [tool.fibrin] setting {sorted(unknown)[0]!r}")
        default = metadata.canonical_name.replace("-", "_")
        module = _get(table, "module-name", default, str)
        for part in module.split("."):
            identifier(part, "module-name component")
        namespace = _get(table, "namespace", default, str)
        if not re.fullmatch(r"[a-zA-Z_]\w*(\.[a-zA-Z_]\w*)*", namespace, re.ASCII):
            raise FibrinError(f"invalid Blood namespace {namespace!r}")
        if namespace.split(".")[0] in {"py", "std", "fibrin_gen"}:
            raise FibrinError(f"{namespace} is reserved. Set [tool.fibrin].namespace")
        source = contained(root, Path(_get(table, "source", "src", str)))
        python_source = contained(root, Path(_get(table, "python-source", "python", str)))
        manifest = None
        if "manifest-path" in table:
            manifest = contained(root, Path(_get(table, "manifest-path", "", str)))
            if manifest.name != "package.blood" or not manifest.is_file():
                raise FibrinError("manifest-path must point to a Blood package.blood file")
        include = _get(table, "include", [], list)
        for pattern in include:
            if not isinstance(pattern, str) or not pattern:
                raise FibrinError("include must contain glob strings")
            contained(root, Path(pattern))
        toolchain = _get(table, "toolchain", TOOLCHAIN, str)
        if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", toolchain):
            raise FibrinError("toolchain must be a Blood version like 0.0.28")
        abi3 = table.get("abi3")
        if (
            abi3 is not None
            and type(abi3) is not bool
            and (not isinstance(abi3, str) or not re.fullmatch(r"3\.1(?:[1-5]|5t)", abi3))
        ):
            raise FibrinError("abi3 must be true, false, a version from 3.11 to 3.15, or '3.15t'")
        return cls(
            root,
            metadata,
            module,
            namespace,
            source,
            python_source,
            toolchain,
            _get(table, "explicit", False, bool),
            abi3,
            manifest,
            tuple(include),
            _get(table, "doc", metadata.description or "", str),
            _get(table, "gil-used", False, bool),
            validate_policy(_get(table, "compatibility", "native", str)),
        )


def cache_dir() -> Path:
    override = os.environ.get("FIBRIN_CACHE_DIR")
    root = (
        Path(override)
        if override
        else Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "fibrin"
    )
    root = root.expanduser().resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    return root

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
from .manifest import pinned_toolchain, source_directory
from .paths import contained as contained
from .paths import files
from .portability import validate_policy
from .signatures import identifier
from .toolchain import Target
from .verify_config import Verification, settings

TOOLCHAIN = "0.0.30"


def _get(table: dict, key: str, default: Any, kind: type) -> Any:
    value = table.get(key, default)
    if not isinstance(value, kind):
        raise FibrinError(f"[tool.fibrin].{key} needs a {kind.__name__} value")
    return value


def _patterns(root: Path, table: dict, key: str) -> tuple[str, ...]:
    patterns = _get(table, key, [], list)
    for pattern in patterns:
        if not isinstance(pattern, str) or not pattern:
            raise FibrinError(f"{key} must contain glob strings")
        contained(root, Path(pattern))
    return tuple(patterns)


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
    native_inputs: tuple[str, ...] = ()
    rich_errors: bool = False
    test_runner: str = "auto"
    toolchain_source: str = "Fibrin default"
    verify: tuple[Verification, ...] = ()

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
            if p.suffix.lower()
            not in (
                ".pyc",
                ".pyo",
                ".pyd",
                ".so",
                ".dylib",
                ".a",
                ".o",
                ".dll",
                ".lib",
                ".pdb",
                ".exp",
                ".obj",
            )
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
            "rich-errors",
            "test-runner",
            "verify",
            "toolchain",
            "abi3",
            "gil-used",
            "compatibility",
            "manifest-path",
            "native-inputs",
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
            if "source" not in table:
                source = source_directory(manifest)
        include = _patterns(root, table, "include")
        native_inputs = _patterns(root, table, "native-inputs")
        if native_inputs and manifest is None:
            raise FibrinError("native-inputs requires manifest-path")
        pin = pinned_toolchain(root, manifest) if manifest else None
        toolchain = _get(table, "toolchain", pin[0] if pin else TOOLCHAIN, str)
        if pin and toolchain != pin[0]:
            raise FibrinError(
                f"Blood toolchain mismatch: pyproject.toml pins {toolchain}, {pin[1]} pins {pin[0]}"
            )
        source_name = (
            "pyproject.toml" if "toolchain" in table else pin[1] if pin else "Fibrin default"
        )
        runner = _get(table, "test-runner", "auto", str)
        if runner not in {"auto", "pytest", "unittest"}:
            raise FibrinError("test-runner must be auto, pytest or unittest")
        if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", toolchain):
            raise FibrinError("toolchain must be a Blood version like 0.0.30")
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
            include,
            _get(table, "doc", metadata.description or "", str),
            _get(table, "gil-used", False, bool),
            validate_policy(_get(table, "compatibility", "native", str)),
            native_inputs,
            _get(table, "rich-errors", False, bool),
            runner,
            source_name,
            settings(root, table.get("verify", {})),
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

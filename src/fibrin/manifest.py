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

# Read only the string fields needed for staging and the final native link.
# Blood validates the unmodified manifest and resolves the dependency graph.
_TOKENS = re.compile(r'"(?:\\.|[^"\\])*"|//[^\n]*|[\w.]+|[^\s,]')
_LINK_FIELDS = ("libs", "lib_dirs", "ld_flags", "frameworks")


@dataclass(frozen=True)
class _Field:
    key: str
    values: tuple[str, ...]
    start: int
    end: int
    section: str


def _fields(path: Path, text: str, fields: tuple[str, ...]) -> Iterable[_Field]:
    matches = [m for m in _TOKENS.finditer(text) if not m[0].startswith("//")]
    tokens = [m[0] for m in matches]
    depth = 0
    sections = [""]
    for i, key in enumerate(tokens[:-2]):
        if key == "{":
            depth += 1
            sections.append(sections[-1])
            if i >= 3 and tokens[i - 1] == "Link" and tokens[i - 2] == ":":
                sections[-1] = tokens[i - 3]
        elif key == "}":
            depth -= 1
            if len(sections) > 1:
                sections.pop()
        if key not in fields or tokens[i + 1] != ":":
            continue
        if key in ("name", "toolchain") and depth != 1:
            continue
        start = end = i + 2
        if tokens[start] == "[":
            try:
                end = tokens.index("]", start + 1)
            except ValueError as exc:
                raise FibrinError(f"{path}: unterminated {key} list") from exc
            names = tokens[start + 1 : end]
        else:
            names = [tokens[start]]
        values = []
        for name in names:
            try:
                value = json.loads(name)
            except ValueError as exc:
                raise FibrinError(f"{path}: expected a quoted string in {key}") from exc
            if key == "src" and value == "":
                continue  # Blood treats an empty source path as the default.
            if not isinstance(value, str) or not value:
                raise FibrinError(f"{path}: expected a nonempty string in {key}")
            values.append(value)
        if values:
            yield _Field(
                key, tuple(values), matches[start].start(), matches[end].end(), sections[-1]
            )


def _paths(manifest: Path, *fields: str) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {}
    for field in _fields(manifest, manifest.read_text(encoding="utf-8"), fields):
        result.setdefault(field.key, []).extend(field.values)
    return result


@dataclass(frozen=True)
class NativeLink:
    name: str
    manifest: Path
    original: str
    static: str
    args: tuple[str, ...]

    @classmethod
    def read(cls, path: Path, platform: str) -> NativeLink:
        """Move final-link options out of a checked, staged staticlib manifest."""
        text = path.read_text(encoding="utf-8")
        fields = list(_fields(path, text, ("name", *_LINK_FIELDS)))
        name = next((f.values[0] for f in fields if f.key == "name"), "")
        if not name:
            raise FibrinError(f"{path}: missing package name")
        target = "macos" if platform == "darwin" else platform
        settings = [f for f in fields if f.key in _LINK_FIELDS and f.section in ("common", target)]
        static = text
        for field in reversed(settings):
            static = static[: field.start] + "[]" + static[field.end :]
        args: list[str] = []
        # Section order is defined by Blood, independent of declaration order.
        for section in ("common", target):
            for field in settings:
                if field.section != section:
                    continue
                for value in field.values:
                    if field.key == "libs":
                        if not value.startswith("optional="):
                            args.append("-l" + value)
                    elif field.key == "frameworks":
                        if platform == "darwin":
                            args.extend(["-framework", value])
                    elif field.key == "lib_dirs" or value.startswith("-L"):
                        folder = Path(value.removeprefix("-L"))
                        if not folder.is_absolute():
                            folder = contained(path.parent, folder)
                        args.append("-L" + str(folder))
                    elif value == "-pthread" or value.startswith("-Wl,-rpath,"):
                        args.append(value)
                    else:
                        raise FibrinError(f"{path}: unsupported native linker flag {value!r}")
        return cls(name, path, text, static, tuple(args))


def source_directory(manifest: Path) -> Path:
    """Use the package's own source directory before falling back to its root."""
    options = _paths(manifest, "src")
    if "src" in options:
        return contained(manifest.parent, Path(options["src"][0]))
    src = contained(manifest.parent, Path("src"))
    return src if src.is_dir() else manifest.parent


def _workspace(root: Path, manifest: Path) -> Path | None:
    for directory in manifest.parents:
        path = directory / "workspace.blood"
        if path.is_file():
            return contained(root, path.relative_to(root))
        if directory == root:
            break
    return None


def pinned_toolchain(root: Path, manifest: Path) -> tuple[str, str] | None:
    """Read only the selected member and its enclosing workspace."""
    pin = None
    for path in (_workspace(root, manifest), manifest):
        if path is None:
            continue
        for version in _paths(path, "toolchain").get("toolchain", []):
            source = path.relative_to(root).as_posix()
            if pin and pin[0] != version:
                raise FibrinError(
                    f"Blood toolchain mismatch: {pin[1]} pins {pin[0]}, {source} pins {version}"
                )
            pin = version, source
    return pin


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
        workspace = _workspace(root, selected)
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
        # C sources may #include a second translation fragment or #embed
        # binary data. Stage those inputs without compiling them separately.
        for pattern in project.native_inputs:
            matches = {
                contained(root, path.relative_to(root))
                for path in root.glob(pattern)
                if not ignored(path.relative_to(root), source=True) and path.is_file()
            }
            if not matches:
                raise FibrinError(f"native-inputs pattern {pattern!r} matched no files")
            if any(path.suffix == ".blood" for path in matches):
                raise FibrinError(
                    f"native-inputs pattern {pattern!r} matched Blood sources. "
                    "Select only the auxiliary files used by native code"
                )
            sources.update(matches)
        primary = Path("src")
        for manifest in sorted(members):
            options = _paths(
                manifest, "src", "c_sources", "include_dirs", "lib_dirs", "libs", "ld_flags"
            )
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
            # Only named archives are build inputs. Never recursively package
            # a vendor directory or import libraries from a host system path.
            dirs = [*options.get("lib_dirs", [])]
            dirs.extend(v[2:] for v in options.get("ld_flags", []) if v.startswith("-L"))
            for lib_dir in dirs:
                if Path(lib_dir).is_absolute():
                    continue
                for lib in options.get("libs", []):
                    name = lib.removeprefix("optional=")
                    for filename in (f"lib{name}.a", f"{name}.lib"):
                        archive = contained(manifest.parent, Path(lib_dir) / filename)
                        if archive.is_file():
                            sources.add(archive)
        return cls(
            selected.parent.relative_to(root),
            primary,
            base.relative_to(root),
            tuple(sorted(sources)),
        )


def windows_link(text: str, additions: dict[str, list[str]]) -> str:
    """Add the bridge to a staged Ffi.windows link while retaining user inputs."""
    matches = [m for m in _TOKENS.finditer(text) if not m[0].startswith("//")]
    tokens = [m[0] for m in matches]

    def after(pattern: list[str]) -> int | None:
        for i in range(len(tokens) - len(pattern) + 1):
            if tokens[i : i + len(pattern)] == pattern:
                return i + len(pattern) - 1
        return None

    start = after(["Ffi", "{"])
    if start is None:
        raise FibrinError("Windows extension builds require an ffi: Ffi { ... } declaration")
    window = after(["windows", ":", "Link", "{"])
    missing = dict(additions)
    if window is not None:
        # Insert at the opening bracket so empty lists and trailing commas work.
        for i in range(window + 1, len(tokens)):
            if tokens[i] == "}":
                break
            if tokens[i] in missing and tokens[i + 1 : i + 3] == [":", "["]:
                values = missing.pop(tokens[i])
                pos = matches[i + 2].end()
                payload = json.dumps(values)[1:-1]
                if tokens[i + 3 : i + 4] != ["]"]:
                    payload += ", "
                text = text[:pos] + payload + text[pos:]
                # Token offsets in the remainder of the original text moved.
                return windows_link(text, missing) if missing else text
    fields = ", ".join(f"{key}: {json.dumps(values)}" for key, values in missing.items())
    if window is None:
        fields = "windows: Link { " + fields + " }"
    pos = matches[start if window is None else window].end()
    return text[:pos] + "\n" + fields + "\n" + text[pos:]

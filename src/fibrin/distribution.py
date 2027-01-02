"""Deterministic platform wheels, editable wheels and source distributions."""

from __future__ import annotations

import base64
import csv
import gzip
import hashlib
import io
import os
import shutil
import tarfile
import tempfile
import time
import zipfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from packaging.tags import parse_tag

from . import __version__
from .compiler import Artifact, Build, build_dir
from .errors import FibrinError
from .manifest import Layout
from .paths import contained, files, ignored
from .portability import linux_policy, repair
from .project import Project
from .toolchain import Target


def _epoch() -> int:
    raw = os.environ.get("SOURCE_DATE_EPOCH", "0")
    if not raw.isdecimal() or len(raw) > 10 or int(raw) > 0xFFFFFFFF:
        raise FibrinError("SOURCE_DATE_EPOCH must be a nonnegative 32-bit integer")
    return int(raw)


@contextmanager
def atomic_output(dest: Path) -> Iterator[Path]:
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".fibrin-") as staging:
        temp = Path(staging) / dest.name
        yield temp
        temp.replace(dest)


def _core_metadata(project: Project) -> bytes:
    md = project.metadata
    if md.auto_metadata_version == "2.1":
        md.metadata_version = "2.2"
    return bytes(md.as_rfc822())


def metadata_files(project: Project, tag: str) -> dict[str, bytes]:
    md = project.metadata
    entries = md.entrypoints.copy()
    if md.scripts:
        entries["console_scripts"] = md.scripts
    if md.gui_scripts:
        entries["gui_scripts"] = md.gui_scripts
    tags = "".join(f"Tag: {value}\n" for value in sorted(parse_tag(tag), key=str))
    values = {
        "METADATA": _core_metadata(project),
        "WHEEL": (
            f"Wheel-Version: 1.0\nGenerator: fibrin {__version__}\nRoot-Is-Purelib: false\n{tags}"
        ).encode(),
    }
    if entries:
        sections = []
        for group, items in sorted(entries.items()):
            lines = [f"[{group}]", *(f"{k} = {v}" for k, v in sorted(items.items()))]
            sections.append("\n".join(lines))
        values["entry_points.txt"] = ("\n\n".join(sections) + "\n").encode()
    for file in md.license_files or []:
        values["licenses/" + file.as_posix()] = contained(project.root, file).read_bytes()
    return values


def prepare_metadata(project: Project, target: Target, dest: Path) -> str:
    project.check_interpreter(target)
    for name, data in metadata_files(project, target.tag(project.abi3)).items():
        # A portable archive's final platform tags depend on ELF inspection.
        # Generate WHEEL alongside RECORD after the platform check.
        if name == "WHEEL" and linux_policy(project.compatibility, target):
            continue
        path = dest / project.dist_info / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return project.dist_info


def _wheel_contents(project: Project, artifact: Artifact) -> dict[str, Path | bytes]:
    contents: dict[str, Path | bytes] = {}
    for path in project.python_files:
        relative = path.relative_to(project.python_source)
        if relative.parts[0].endswith((".dist-info", ".data")) or path.suffix == ".pth":
            raise FibrinError(f"unexpected file in python-source: {relative}")
        contents[relative.as_posix()] = path
    base = project.module_path
    if (
        base.with_suffix(".py").as_posix() in contents
        or (base / "__init__.py").as_posix() in contents
    ):
        raise FibrinError(
            f"Python code shadows native module {project.module!r}. Use a dotted module-name"
        )
    contents[(base.parent / artifact.extension.name).as_posix()] = artifact.extension
    contents.setdefault(base.with_suffix(".pyi").as_posix(), artifact.stubs)
    if len(base.parts) > 1:
        contents.setdefault(base.parts[0] + "/py.typed", b"")
    return contents


@contextmanager
def _editable(
    project: Project, artifact: Artifact, contents: dict[str, Path | bytes]
) -> Iterator[dict[str, Path | bytes]]:
    # Activate only after wheel creation and installation both succeed.
    root = contained(project.root, Path(".fibrin") / "editable" / artifact.tag)
    if "\n" in str(root) or "\r" in str(root):
        raise FibrinError("editable install paths cannot contain newlines")
    if root.is_symlink():
        raise FibrinError(f"unexpected symlink at editable build path {root}")
    root.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=root.parent, prefix="stage-") as tmp:
        stage = Path(tmp) / "next"
        previous = Path(tmp) / "previous"
        for name, source in contents.items():
            dest = stage / name
            dest.parent.mkdir(exist_ok=True, parents=True)
            if isinstance(source, bytes):
                dest.write_bytes(source)
            elif source.is_relative_to(project.python_source):
                try:
                    dest.symlink_to(source)
                except OSError as exc:
                    # Windows symlinks can require Developer Mode.
                    if getattr(exc, "winerror", None) != 1314:
                        raise
                    shutil.copyfile(source, dest)
            else:
                shutil.copyfile(source, dest)
        yield {f"{project.dist_name}.pth": (str(root) + "\n").encode()}
        if root.exists():
            root.rename(previous)
        try:
            stage.rename(root)
        except BaseException:
            if previous.exists():
                previous.rename(root)
            raise


def _zip(
    dest: Path, project: Project, contents: dict[str, Path | bytes], metadata: dict[str, bytes]
) -> None:
    timestamp = time.gmtime(max(_epoch(), 315532800))[:6]
    record = io.StringIO(newline="")
    rows = csv.writer(record, lineterminator="\n")
    with zipfile.ZipFile(dest, "w") as archive:

        def put(name: str, data: bytes, *, track: bool = True) -> None:
            item = zipfile.ZipInfo(name, date_time=timestamp)
            item.create_system = 3
            item.external_attr = 0o100644 << 16
            archive.writestr(item, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
            if track:
                digest = (
                    base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
                )
                rows.writerow([name, f"sha256={digest}", len(data)])

        for name, source in sorted(contents.items()):
            put(name, source if isinstance(source, bytes) else source.read_bytes())
        for name, data in sorted(metadata.items()):
            if name != "RECORD":
                put(project.dist_info + "/" + name, data)
        last = project.dist_info + "/RECORD"
        rows.writerow([last, "", ""])
        put(last, record.getvalue().encode(), track=False)


def _repack(project: Project, source: Path, dest: Path) -> None:
    """Normalize timestamps and rebuild RECORD after a binary repair."""
    contents: dict[str, Path | bytes] = {}
    metadata: dict[str, bytes] = {}
    prefix = project.dist_info + "/"
    with zipfile.ZipFile(source) as archive:
        for entry in archive.infolist():
            if entry.is_dir():
                continue
            name = entry.filename
            if name.startswith(prefix):
                metadata[name.removeprefix(prefix)] = archive.read(entry)
            else:
                contents[name] = archive.read(entry)
    if not {"WHEEL", "METADATA"}.issubset(metadata):
        raise FibrinError("repaired wheel lost distribution metadata")
    _zip(dest, project, contents, metadata)


def wheel_from_build(
    build: Build,
    target: Target,
    dest: Path,
    *,
    editable: bool = False,
    metadata_directory: Path | None = None,
    install: Callable[[Path], None] | None = None,
) -> Path:
    project = build.project
    policy = None if editable else linux_policy(project.compatibility, target)
    artifact = build.compile(target)
    path = dest / f"{project.basename}-{artifact.tag}.whl"
    metadata = metadata_files(project, artifact.tag)
    if metadata_directory:
        directory = metadata_directory.resolve()
        if (directory / project.dist_info).is_dir():
            directory /= project.dist_info
        if not (directory / "METADATA").is_file():
            raise FibrinError(f"prepared metadata is missing from {directory}")
        for file in files(directory, directory):
            metadata[file.relative_to(directory).as_posix()] = file.read_bytes()
    contents = _wheel_contents(project, artifact)
    if editable:
        with _editable(project, artifact, contents) as overlay:
            with atomic_output(path) as temp:
                _zip(temp, project, overlay, metadata)
            if install:
                install(path)
    elif policy:
        local = build.work / path.name
        _zip(local, project, contents, metadata)
        repaired = repair(
            local,
            build.work / ("repaired-" + artifact.tag),
            project.compatibility,
            policy,
            verbose=build.verbose,
        )
        path = dest / repaired.name
        with atomic_output(path) as temp:
            _repack(project, repaired, temp)
    else:
        with atomic_output(path) as temp:
            _zip(temp, project, contents, metadata)
    return path


def wheel(
    project: Project,
    target: Target,
    dest: Path,
    *,
    editable: bool = False,
    metadata_directory: Path | None = None,
    **build_options: bool,
) -> Path:
    with build_dir(project, **build_options) as build:
        return wheel_from_build(
            build, target, dest, editable=editable, metadata_directory=metadata_directory
        )


def wheels(
    project: Project,
    targets: list[Target],
    dest: Path,
    *,
    validate: bool = False,
    **build_options: bool,
) -> list[Path]:
    """Compile Blood once, then link and package each distinct ABI."""
    distinct: dict[str, Target] = {}
    for target in targets:
        project.check_interpreter(target)
        linux_policy(project.compatibility, target)
        tag = target.tag(project.abi3)
        if tag not in distinct or target.version < distinct[tag].version:
            distinct[tag] = target
    with build_dir(project, **build_options) as build:
        if len(distinct) == 1 and not validate:
            return [wheel_from_build(build, next(iter(distinct.values())), dest)]
        # Finish all compilations and audits before replacing any previous
        # artifacts that a user might already have in their output directory.
        staged = [wheel_from_build(build, t, build.work / "output") for t in distinct.values()]
        if validate:
            from .validation import validate_wheel

            for tag, path in zip(distinct, staged, strict=True):
                group = {t.executable: t for t in targets if t.tag(project.abi3) == tag}
                validate_wheel(project, path, list(group.values()), verbose=build.verbose)
        for path in staged:
            with atomic_output(dest / path.name) as temp:
                shutil.copyfile(path, temp)
        return [dest / path.name for path in staged]


def source_files(p: Project) -> list[Path]:
    """All project inputs that must survive a source distribution round trip."""
    paths = {p.root / "pyproject.toml", *p.sources, *p.python_files}
    paths.update(Layout.resolve(p).inputs)
    for check in p.verify:
        if not check.reference:
            continue
        reference = check.source(p.root)
        if reference.is_file():
            paths.add(reference)
    regressions = contained(p.root, Path("tests/fibrin"))
    paths.update(path for path in regressions.glob("*.json") if path.is_file())
    md = p.metadata
    if md.readme and md.readme.file:
        paths.add(md.readme.file)
    if md.license and not isinstance(md.license, str) and md.license.file:
        paths.add(md.license.file)
    for file in md.license_files or []:
        paths.add(p.root / file)
    for pattern in ("LICENSE*", "NOTICE*", "README*", *p.include):
        for path in p.root.glob(pattern):
            if ignored(path.relative_to(p.root)):
                continue
            for item in files(p.root, path):
                if item.suffix not in (".pyc", ".pyo", ".so", ".a", ".o", ".whl"):
                    paths.add(item)
    return sorted(contained(p.root, path.relative_to(p.root)) for path in paths)


def sdist(project: Project, dest: Path) -> Path:
    path = dest / (project.basename + ".tar.gz")
    epoch = _epoch()
    content = {
        p.relative_to(project.root).as_posix(): p.read_bytes() for p in source_files(project)
    }
    content["PKG-INFO"] = _core_metadata(project)
    with (
        atomic_output(path) as temp,
        temp.open("wb") as stream,
        gzip.GzipFile(fileobj=stream, filename="", mode="wb", mtime=epoch) as zipped,
        tarfile.open(fileobj=zipped, mode="w", format=tarfile.PAX_FORMAT) as archive,
    ):
        for name, data in sorted(content.items()):
            info = tarfile.TarInfo(project.basename + "/" + name)
            info.size = len(data)
            info.mtime = epoch
            info.mode = 0o644
            archive.addfile(info, io.BytesIO(data))
    return path

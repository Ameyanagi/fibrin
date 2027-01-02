"""Check the final packaged bytes, including the result of any Linux repair."""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import re
import shutil
import stat
import tempfile
import zipfile
import zlib
from email.parser import BytesParser
from pathlib import Path, PurePosixPath

from packaging.metadata import Metadata
from packaging.tags import Tag, parse_tag
from packaging.utils import canonicalize_name, parse_wheel_filename

from .errors import FibrinError
from .portability import linux_policy
from .project import Project
from .testing import import_wheel
from .toolchain import Target, run


def _members(archive: zipfile.ZipFile, project: Project, windows: bool) -> set[str]:
    names = set()
    seen: set[str] = set()
    for entry in archive.infolist():
        name = entry.filename
        parts = name.split("/")
        if (
            any(part in ("", ".", "..") for part in parts)
            or "\\" in name
            or ":" in name
            or stat.S_ISLNK(entry.external_attr >> 16)
            or (parts[0].endswith(".dist-info") and parts[0] != project.dist_info)
        ):
            raise FibrinError(f"unsafe or unexpected wheel entry {name!r}")
        key = name.casefold() if windows else name
        if key in seen:
            raise FibrinError(f"duplicate wheel entry {name!r}")
        seen.add(key)
        names.add(name)
    record = project.dist_info + "/RECORD"
    rows = csv.reader(io.StringIO(archive.read(record).decode("utf-8"), newline=""), strict=True)
    missing = names.copy()
    for row in rows:
        if len(row) != 3 or row[0] not in missing:
            raise FibrinError(f"unexpected RECORD row {row!r}")
        name, digest, size = row
        missing.remove(name)
        if name == record:
            if digest or size:
                raise FibrinError("RECORD must not hash itself")
            continue
        content = archive.read(name)
        encoded = base64.urlsafe_b64encode(hashlib.sha256(content).digest()).rstrip(b"=").decode()
        if digest != f"sha256={encoded}" or size != str(len(content)):
            raise FibrinError(f"wheel RECORD hash or size mismatch for {name}")
    if missing:
        raise FibrinError(f"wheel RECORD does not list {min(missing)}")
    return names


def _metadata(archive: zipfile.ZipFile, project: Project, tags: frozenset[Tag]) -> None:
    info = project.dist_info + "/"
    md = Metadata.from_email(archive.read(info + "METADATA"), validate=True)
    if (canonicalize_name(md.name), md.version, md.requires_python) != (
        project.metadata.canonical_name,
        project.metadata.version,
        project.metadata.requires_python,
    ):
        raise FibrinError(
            "wheel METADATA does not match the project's name, version or Python requirement"
        )
    wheel = BytesParser().parsebytes(archive.read(info + "WHEEL"))
    declared = {tag for value in wheel.get_all("Tag", []) for tag in parse_tag(value)}
    if (
        wheel.defects
        or declared != tags
        or wheel.get_all("Wheel-Version") != ["1.0"]
        or [v.lower() for v in wheel.get_all("Root-Is-Purelib", [])] != ["false"]
    ):
        raise FibrinError("invalid native WHEEL metadata or filename tags")


def _tags(project: Project, target: Target, tags: frozenset[Tag]) -> None:
    expected = parse_tag(target.tag(project.abi3))
    policy = linux_policy(project.compatibility, target)
    if not policy:
        if tags != expected:
            raise FibrinError(f"unexpected platform or ABI. Expected {target.tag(project.abi3)}")
        return
    platforms = {tag.platform for tag in tags}
    if (
        {(t.interpreter, t.abi) for t in tags} != {(t.interpreter, t.abi) for t in expected}
        or any(
            project.compatibility.startswith(family) and not p.startswith(family)
            for family in ("manylinux", "musllinux")
            for p in platforms
        )
        or any(
            not p.startswith(("musllinux", "manylinux")) or not p.endswith("_" + target.machine)
            for p in platforms
        )
        or (policy != "auto" and policy not in platforms)
    ):
        raise FibrinError(
            f"wheel tags do not match {project.compatibility} and the selected Python ABI"
        )


def _extension(project: Project, target: Target, tree: Path, verbose: bool) -> None:
    """Inspect the packaged module after linking and any platform repair."""
    file = str((tree / project.module_path).with_suffix(target.suffix(project.abi3)))
    symbol = ("PyModExport_" if project.abi3 == "3.15t" else "PyInit_") + project.leaf
    if target.platform == "win32":
        # The Blood cdylib also exports native entry points on Windows.
        # CPython itself verifies the initializer on import on every build.
        if reader := shutil.which("llvm-readobj"):
            output = run([reader, "--coff-exports", file], verbose=verbose)
            names = re.findall(r"^\s*Name: (Py(?:Init|ModExport)_\w+)", output, re.MULTILINE)
            if names != [symbol]:
                raise FibrinError(f"unexpected Python exports in {file}. Expected {symbol}")
        return
    mac = target.platform == "darwin"
    nm = shutil.which("nm") or shutil.which("llvm-nm")
    if not nm:
        raise FibrinError("install nm or llvm-nm to validate native exports")
    args = ["-gUj"] if mac else ["-D", "--defined-only", "-j"]
    names = run([nm, *args, file], verbose=verbose).splitlines()
    expected = "_" + symbol if mac else symbol
    if names != [expected]:
        raise FibrinError(
            f"unexpected exports in {file}. Expected only {expected}, found {names[:5]}"
        )
    if mac:
        commands = run(["otool", "-l", file], verbose=verbose)
        minimum = re.search(r"^\s*minos\s+(\d+)\.(\d+)", commands, re.MULTILINE)
        if not minimum or tuple(map(int, minimum.groups())) > (15, 0):
            raise FibrinError(f"cannot confirm the macOS 15.0 deployment target in {file}")
        if project.compatibility == "pypi":
            libraries = run(["otool", "-L", file], verbose=verbose)
            for entry in libraries.splitlines()[1:]:
                path = entry.strip().partition(" (compatibility version")[0]
                if path.startswith("/") and not path.startswith(("/usr/lib/", "/System/Library/")):
                    raise FibrinError(f"macOS wheel links to a local library at {path}")


def validate_wheel(
    project: Project, path: Path, targets: list[Target], *, verbose: bool = False
) -> None:
    """Audit one wheel and import it in every interpreter selected for its tag."""
    print(f"Validating {path.name}", flush=True)
    if not targets:
        raise FibrinError("wheel validation needs at least one target interpreter")
    try:
        name, version, build, tags = parse_wheel_filename(path.name)
        if (name, version, build) != (
            project.metadata.canonical_name,
            project.metadata.version,
            (),
        ):
            raise FibrinError("wheel filename does not match the project name and version")
        with tempfile.TemporaryDirectory(dir=path.parent, prefix="validate-") as tmp:
            tree = Path(tmp)
            with zipfile.ZipFile(path) as archive:
                names = _members(archive, project, targets[0].platform == "win32")
                _metadata(archive, project, tags)
                for target in targets:
                    project.check_interpreter(target)
                    _tags(project, target, tags)
                    base = PurePosixPath(*project.module.split("."))
                    for file in (
                        base.with_suffix(".pyi"),
                        base.with_suffix(target.suffix(project.abi3)),
                    ):
                        if file.as_posix() not in names:
                            raise FibrinError(f"wheel is missing {file}")
                archive.extractall(tree)
            if any(t.abi in ("abi3", "abi3t") for t in tags):
                audit = shutil.which("abi3audit")
                if not audit:
                    raise FibrinError(
                        "stable ABI validation requires abi3audit. Install fibrin[release]"
                    )
                run([audit, "--strict", str(path)], verbose=verbose)
            _extension(project, targets[0], tree, verbose)
            for target in targets:
                import_wheel(project, target, tree)
    except (ValueError, KeyError, csv.Error, zipfile.BadZipFile, zlib.error, ExceptionGroup) as exc:
        raise FibrinError(f"invalid wheel {path.name}: {exc}") from exc

"""Project-scoped development builds and a dependency-free source watcher."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

from .compiler import GENERATOR, Artifact, Build
from .distribution import source_files
from .errors import FibrinError
from .project import Project, cache_dir
from .toolchain import (
    NATIVE,
    ROOT,
    Target,
    blood_env,
    blood_executable,
    cc_command,
    compile_bridge,
    run,
)


def _digest(paths: Iterable[Path]) -> str:
    key = hashlib.sha256()
    for path in sorted(set(paths)):
        key.update(os.fsencode(path))
        key.update(b"\0")
        key.update(hashlib.sha256(path.read_bytes()).digest())
    return key.hexdigest()


def _project_dir(project: Project) -> Path:
    key = hashlib.sha256(os.fsencode(project.root.resolve())).hexdigest()[:32]
    return cache_dir() / "development-v1" / key


@contextmanager
def _locked(project: Project) -> Iterator[Path]:
    directory = _project_dir(project)
    directory.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if directory.parent.is_symlink() or directory.is_symlink():
        raise FibrinError(f"unexpected symlink in development cache {directory}")
    # The lock lives outside the tree so clean cannot unlink an active lock.
    with directory.with_suffix(".lock").open("a+b") as lock:
        if sys.platform == "win32":
            import msvcrt

            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX)
        yield directory


def clean(project: Project) -> None:
    """Do not remove installed editable modules, other projects or distribution files."""
    with _locked(project) as directory:
        if directory.exists():
            shutil.rmtree(directory)


def _tool(command: list[str], version: str) -> list:
    binary = Path(command[0]).resolve()
    stat = binary.stat()
    return [
        command,
        str(binary),
        stat.st_size,
        stat.st_mtime_ns,
        version,
    ]


class _DevelopmentBuild(Build):
    """A stable compiler database and a fresh source snapshot on each invocation."""

    _staged = False
    _context: str | None = None

    @property
    def store(self) -> Path:
        return self.work.parent / "store"

    def stage(self) -> None:
        if not self._staged:
            super().stage()
            self._staged = True

    def _key(self, target: Target) -> str | None:
        p = self.project
        # External headers, libraries, dynamic compiler flags and untracked
        # dependencies can change without any change in the project tree.
        if p.native_inputs or any(
            os.environ.get(k)
            for k in ("CFLAGS", "CPPFLAGS", "LDFLAGS", "CPATH", "C_INCLUDE_PATH", "LIBRARY_PATH")
        ):
            return None
        for path in self.layout.inputs:
            if path.name == "package.blood" and re.search(
                r"\b(?:c_sources|include_dirs|lib_dirs|c_flags|ld_flags|libs|deps)\s*:",
                path.read_text(encoding="utf-8"),
            ):
                return None
        self.stage()
        sources = [
            x
            for x in (self.work / "package").rglob("*")
            if x.is_file() and x != self.source / "fibrin_bindings.blood"
        ]
        files = list(ROOT.glob("*.py"))
        files.extend(GENERATOR.rglob("*.blood"))
        files.extend(f for f in NATIVE.rglob("*") if f.is_file())
        if target.platform == "win32":
            from .windows import import_library

            files.append(import_library(target, p.abi3))
        for header in (target.include, target.platinclude):
            if header:
                files.extend(Path(header).rglob("*.h"))
        env = blood_env(p.toolchain, self.offline or not p.manifest)
        cc = cc_command()
        state = (
            _digest(files),
            asdict(target),
            p.module,
            p.namespace,
            str(p.metadata.version),
            p.explicit,
            p.abi3,
            p.doc,
            p.rich_errors,
            p.gil_used,
            self.strip,
            self.offline,
            _tool([blood_executable()], self.compiler_version),
            _tool(cc, run([*cc, "--version"], env=env)),
            {
                k: v
                for k, v in env.items()
                if k.startswith("BLOOD_")
                or k
                in (
                    "PATH",
                    "SDKROOT",
                    "MACOSX_DEPLOYMENT_TARGET",
                    "INCLUDE",
                    "LIB",
                    "SOURCE_DATE_EPOCH",
                )
            },
        )
        self._context = hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()
        return self._context + _digest(sources)

    def bridge(self, target: Target, flags: list[str]) -> Path | None:
        if not self._context or target.platform == "win32":
            return None
        slot = self.work.parent / target.tag(self.project.abi3)
        slot.mkdir(mode=0o700, exist_ok=True)
        obj = slot / "bridge.o"
        stamp = slot / "bridge.json"
        key = self._context + _digest(
            [self.work / "fibrin_extension.c", self.work / "fibrin_api.h"]
        )
        if (
            stamp.is_file()
            and obj.is_file()
            and stamp.read_bytes() == json.dumps([key, _digest([obj])]).encode()
        ):
            if self.verbose:
                print("Reusing compiled Python adapter", file=sys.stderr)
            return obj
        stamp.unlink(missing_ok=True)
        compile_bridge(self.work, obj, flags, self.verbose)
        stamp.write_bytes(json.dumps([key, _digest([obj])]).encode())
        return obj

    def compile(self, target: Target) -> Artifact:
        p = self.project
        p.check_interpreter(target)
        tag = target.tag(p.abi3)
        slot = self.work.parent / tag
        stamp = slot / "result.json"
        native = slot / (p.leaf + target.suffix(p.abi3))
        stubs = slot / "interface.pyi"
        key = self._key(target)
        if key and stamp.is_file() and native.is_file() and stubs.is_file():
            expected = json.dumps([key, _digest([native, stubs])]).encode()
            if stamp.read_bytes() == expected:
                if self.verbose:
                    print(f"Reusing {p.module} ({tag})", file=sys.stderr)
                return Artifact(native, stubs, None, tag)
        result = super().compile(target)
        if key:
            slot.mkdir(mode=0o700, exist_ok=True)
            stamp.unlink(missing_ok=True)
            shutil.copyfile(result.extension, native)
            shutil.copyfile(result.stubs, stubs)
            stamp.write_bytes(json.dumps([key, _digest([native, stubs])]).encode())
        return result


@contextmanager
def development_dir(project: Project, verbose: bool, strip: bool, offline: bool) -> Iterator[Build]:
    with _locked(project) as directory:
        work = directory / project.toolchain / "stage"
        if work.exists():
            shutil.rmtree(work)
        work.mkdir(mode=0o700, parents=True)
        try:
            yield _DevelopmentBuild(project, work, verbose, False, strip, offline)
        finally:
            shutil.rmtree(work)


def watch(path: Path, rebuild: Callable[[Project], int], interval: float = 0.3) -> None:
    """Wait for two matching snapshots after an edit and survive broken sources."""
    previous = pending = error = None
    print(f"Watching {path} (Ctrl+C to stop)", flush=True)
    while True:
        try:
            project = Project.load(path)
            state = _digest(source_files(project))
            if previous is None or (state != previous and state == pending):
                previous = state
                if rebuild(project):
                    raise FibrinError("installation failed")
                print("Ready. Start a new Python process to use the updated extension.", flush=True)
            pending = state
            error = None
        except (FibrinError, OSError, UnicodeError) as exc:
            if str(exc) != error:
                print(f"fibrin: {exc}\nWaiting for edits.", file=sys.stderr, flush=True)
            error = str(exc)
        time.sleep(interval)

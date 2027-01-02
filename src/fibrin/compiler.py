"""Stage a Blood package, reflect public declarations, and link an extension."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from functools import cached_property
from pathlib import Path

from .descriptions import describe
from .diagnostics import SourceMap
from .errors import FibrinError
from .manifest import Layout, NativeLink
from .model import Interface, Module
from .project import TOOLCHAIN, Project, cache_dir
from .signatures import parse_signature
from .toolchain import ROOT, Target, blood_env, blood_executable, blood_version, link, run

RUNTIME = ROOT / "runtime"
GENERATOR = ROOT / "generator"


def _symbol_batches(names: list[str]) -> Iterator[list[str]]:
    """Amortize compiler startup while keeping argv small on Linux and macOS."""
    batch: list[str] = []
    size = 0
    for name in names:
        cost = len(os.fsencode(name)) + 1
        if batch and size + cost > 32768:
            yield batch
            batch = []
            size = 0
        batch.append(name)
        size += cost
    if batch:
        yield batch


def generator(verbose: bool = False) -> Path:
    """Cache only Fibrin's generator, never executables provided by a project."""
    compiler = blood_executable()
    env = blood_env(TOOLCHAIN, offline=True)
    key = hashlib.sha256()
    key.update(blood_version(compiler, TOOLCHAIN, GENERATOR, env).encode())
    for name in ("BLOOD_CPU", "BLOOD_TOOLCHAIN"):
        key.update(env[name].encode())
    for path in sorted(GENERATOR.rglob("*.blood")):
        key.update(path.relative_to(GENERATOR).as_posix().encode())
        key.update(path.read_bytes())
    suffix = ".exe" if sys.platform == "win32" else ""
    dest = cache_dir() / f"fibrin-gen-{key.hexdigest()[:24]}{suffix}"
    if not dest.is_file():
        with tempfile.TemporaryDirectory(dir=dest.parent, prefix="generator-") as tmp:
            temp = Path(tmp)
            binary = temp / ("fibrin-gen" + suffix)
            run(
                [
                    compiler,
                    "--db",
                    str(temp / "store"),
                    "build",
                    "fibrin_gen.main",
                    "-o",
                    str(binary),
                ],
                cwd=GENERATOR,
                env=env,
                verbose=verbose,
            )
            os.replace(binary, dest)
    return dest


@dataclass(frozen=True)
class Artifact:
    extension: Path
    stubs: Path
    spec: Module | None  # A development cache hit needs no reflection.
    tag: str


@dataclass
class Build:
    project: Project
    work: Path
    verbose: bool = False
    release: bool = True
    strip: bool = False
    offline: bool = False
    _generated: Module | None = field(default=None, init=False)
    _compiled: bool = field(default=False, init=False)
    link_args: tuple[str, ...] = field(default=(), init=False)

    @cached_property
    def locations(self) -> SourceMap:
        return SourceMap(self.project.root, self.project.namespace)

    @cached_property
    def layout(self) -> Layout:
        return Layout.resolve(self.project)

    @property
    def package(self) -> Path:
        return self.work / "package" / self.layout.package

    @property
    def source(self) -> Path:
        return self.package / self.layout.source

    @property
    def store(self) -> Path:
        return self.work / "store"

    @cached_property
    def compiler_version(self) -> str:
        p = self.project
        return blood_version(blood_executable(), p.toolchain, p.root, blood_env(p.toolchain, True))

    def blood(
        self, *args: str, quiet: bool = False, allowed_exit_codes: tuple[int, ...] = ()
    ) -> str:
        project = self.project
        _ = self.compiler_version
        env = blood_env(project.toolchain, self.offline or not project.manifest)
        try:
            return run(
                [blood_executable(), "--db", str(self.store), *args],
                cwd=self.package,
                env=env,
                verbose=self.verbose,
                quiet=quiet,
                allowed_exit_codes=allowed_exit_codes,
            )
        except FibrinError as exc:
            raise FibrinError(self.locations.rewrite(str(exc))) from exc

    def has_tests(self) -> bool:
        """Distinguish an untested package from a compiler or test discovery error."""
        raw = self.blood("--json", "test", "--list", quiet=True, allowed_exit_codes=(2,))
        report = json.loads(raw)
        if report.get("ok"):
            return bool(report["listed"])
        if report.get("refusals") == [{"name": "", "why": "no matching tests"}]:
            return False
        raise FibrinError(report.get("message") or f"Blood test discovery failed\n{raw}")

    def stage(self) -> None:
        # Keep original sources and compiler stores out of the installed package.
        p = self.project
        self.source.mkdir(parents=True)
        if p.manifest:
            manifest = p.manifest.read_text(encoding="utf-8")
            if not re.search(r"\bffi\s*:", manifest):
                raise FibrinError(
                    'add ffi: Ffi { symbols: ["fb_*"] } to the selected package.blood'
                )
            for path in self.layout.inputs:
                target = self.work / "package" / path.relative_to(p.root)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
        else:
            manifest = (
                (RUNTIME / "package.blood")
                .read_text(encoding="utf-8")
                .replace(TOOLCHAIN, p.toolchain)
            )
            (self.package / "package.blood").write_text(manifest, encoding="utf-8")
        shutil.copytree(
            RUNTIME / "src",
            self.source / "fibrin_runtime",
            ignore=shutil.ignore_patterns("*_tests.blood", "*_spec.blood", "tests.blood"),
        )
        for original in p.sources:
            relative = original.relative_to(p.source) if p.source.is_dir() else Path(original.name)
            target = self.source / "user" / relative
            target.parent.mkdir(exist_ok=True, parents=True)
            text = original.read_text(encoding="utf-8")
            injected = not re.search(r"(?m)^\s*namespace\s+", text)
            self.locations.track(
                target,
                original,
                int(injected),
                self.package,
                self.work / "package" / self.layout.workspace,
            )
            if injected:
                text = f"namespace {p.namespace}\n" + text
            target.write_text(text, encoding="utf-8")

    @property
    def user_path(self) -> Path:
        base = self.work / "package" / self.layout.workspace
        return (self.source / "user").relative_to(base)

    @cached_property
    def outline(self) -> dict[str, dict]:
        p = self.project
        user = self.user_path.as_posix()
        # Build the typed index once. Without it each reflection query has to
        # recheck the entire staged package. Check the generated code separately.
        self.blood("check", quiet=True)
        outline = json.loads(
            self.blood(
                "--json",
                "map",
                p.namespace + ".*",
                "--outline",
                "--all",
                "--in",
                user,
                quiet=True,
            )
        )
        if not isinstance(outline, list):
            raise FibrinError("the Blood compiler truncated the public interface")
        return {
            entry["name"]: entry
            for entry in outline
            if entry["file"].startswith(user + "/") and entry["name"].startswith(p.namespace + ".")
        }

    @cached_property
    def externs(self) -> frozenset[str]:
        """Resolve only extern services named by a wrapper, including its dependencies."""
        if not self.project.manifest:
            return frozenset()
        externs = {
            name
            for name, entry in self.outline.items()
            if entry["kind"] == "service" and "extern service " in entry["sig"]
        }
        # The wrapper outline is file-scoped. Ask the same checked index about
        # qualified services without loading a potentially huge dependency API.
        names: set[str] = set()
        for entry in self.outline.values():
            if entry["kind"] != "fn" or "needs" not in entry["sig"]:
                continue
            try:
                needs = parse_signature(entry["sig"]).needs
            except FibrinError:
                # Blood-only helpers may have generic signatures. Interface
                # validates every function selected for export separately.
                continue
            names.update(
                name
                for name in needs
                if "." in name and not name.startswith(("std.", "py.")) and name not in externs
            )
        for batch in _symbol_batches(sorted(names)):
            rows = json.loads(self.blood("--json", "map", *batch, "--outline", "--all", quiet=True))
            if not isinstance(rows, list):
                raise FibrinError("the Blood compiler truncated the service interface")
            externs.update(
                row["name"]
                for row in rows
                if row["name"] in names
                and row["kind"] == "service"
                and "extern service " in row["sig"]
            )
        return frozenset(externs)

    def interface(self) -> Module:
        p = self.project
        entries = {
            name: entry
            for name, entry in self.outline.items()
            if entry["kind"] in ("struct", "enum", "fn", "const")
            and (entry["sig"].startswith("pub ") or entry["kind"] in ("struct", "enum"))
            and name != p.namespace + ".main"
        }
        # A name with a second component may be a method or a declaration
        # inside a subnamespace. Only the former belongs to this module.
        names = []
        for name, entry in entries.items():
            path = name.removeprefix(p.namespace + ".").split(".")
            if len(path) == 1:
                names.append(name)
            elif len(path) == 2 and entry["kind"] in ("fn", "const"):
                owner = entries.get(name.rsplit(".", 1)[0])
                if owner and owner["kind"] in ("struct", "enum"):
                    names.append(name)
        names.sort()
        items = []
        for batch in _symbol_batches(names):
            expected = set(batch)
            doc = json.loads(self.blood("--json", "show", "--sig", "--docs", *batch, quiet=True))
            for item in doc.get("items", [doc]):
                if item.get("name") not in expected:
                    raise FibrinError("could not reflect the requested Blood declaration")
                expected.remove(item["name"])
                entry = entries[item["name"]]
                item["kind"] = entry["kind"]
                item["private"] = not item["sig"].startswith("pub ")
                items.append(item)
            if expected:
                raise FibrinError(f"the Blood compiler omitted {min(expected)} from the interface")
        spec = Module(
            p.module, p.namespace, str(p.metadata.version), p.doc, rich_errors=p.rich_errors
        )
        self.locations.symbols = {key: entry["file"] for key, entry in entries.items()}
        try:
            return Interface(
                spec, p.explicit, host=p.manifest is not None, externs=self.externs
            ).load(items)
        except FibrinError as exc:
            name, _, reason = str(exc).partition(": ")
            if name in entries:
                raise FibrinError(self.locations.describe(name, reason)) from exc
            raise

    def generate(self) -> Module:
        if self._generated is not None:
            return self._generated
        self.stage()
        spec = self.interface()
        describe(spec)
        schema = self.work / "interface.json"
        schema.write_text(json.dumps(asdict(spec), ensure_ascii=False), encoding="utf-8")
        run(
            [str(generator(self.verbose)), str(schema), str(self.work)],
            cwd=self.work,
            verbose=self.verbose,
        )
        # Parsing alone accepts duplicate arguments. Compile without executing
        # the stub for check, stubgen and every wheel-building frontend.
        try:
            compile((self.work / "interface.pyi").read_bytes(), "interface.pyi", "exec")
        except SyntaxError as exc:
            raise FibrinError(f"invalid generated Python signature: {exc}") from exc
        shutil.copyfile(self.work / "bindings.blood", self.source / "fibrin_bindings.blood")
        self.locations.adapters(self.work / "bindings.blood", [f.symbol for f in spec.functions])
        self._generated = spec
        return spec

    def _native_links(self) -> list[NativeLink]:
        if not self.project.manifest:
            return []
        package = self.package / "package.blood"
        members = {}
        for path in self.layout.inputs:
            if path.name == "package.blood":
                staged = self.work / "package" / path.relative_to(self.project.root)
                member = NativeLink.read(staged, sys.platform)
                members[member.name] = member
        primary = next(m for m in members.values() if m.manifest == package)
        if not any(m.static != m.original for m in members.values() if m is not primary):
            return [primary] if primary.static != primary.original else []

        # Let Blood identify the selected member's real dependencies. Test-only
        # dependencies and independent members must not add linker requirements.
        found: list[NativeLink] = []
        seen = set()

        def visit(member: NativeLink) -> None:
            if member.name in seen:
                return
            seen.add(member.name)
            info = json.loads(
                run(
                    [blood_executable(), "--json", "pkg", "info", member.name],
                    cwd=self.package,
                    env=blood_env(self.project.toolchain, self.offline),
                )
            )
            for name in info["deps"]:
                if name in members:
                    visit(members[name])
            if member.static != member.original:
                found.append(member)

        visit(primary)
        return list(reversed(found))

    def archive(self) -> None:
        # Static archives have no final linker. Keep the compiler-validated
        # libraries for the extension link, restoring the staged originals for
        # any further checks or tests. Source files are never modified.
        links = self._native_links()
        self.link_args = tuple(arg for member in links for arg in member.args)
        try:
            for member in links:
                member.manifest.write_text(member.static, encoding="utf-8")
            self.blood(
                "build",
                "--emit",
                "staticlib",
                "--rt-prefix",
                "fibrin",
                "--emit-header",
                str(self.work / "fibrin_api.h"),
                "--release" if self.release else "--dev",
                "-o",
                str(self.work / "fibrin.a"),
            )
        finally:
            for member in links:
                member.manifest.write_text(member.original, encoding="utf-8")

    def bridge(self, target: Target, flags: list[str]) -> Path | None:
        return None

    def compile(self, target: Target) -> Artifact:
        p = self.project
        p.check_interpreter(target)
        flags = target.extension_flags(p.abi3, p.leaf, self.work, self.strip)
        if p.gil_used:
            flags.append("-DFIBRIN_GIL_USED=1")
        spec = self.generate()
        native = self.work / (p.leaf + target.suffix(p.abi3))
        if target.platform == "win32":
            from .windows import extension

            extension(self, target, native, flags)
            return Artifact(native, self.work / "interface.pyi", spec, target.tag(p.abi3))
        if not self._compiled:
            self.archive()
            self._compiled = True
        flags.extend(self.link_args)
        link(
            self.work,
            target,
            native,
            flags,
            release=self.release,
            verbose=self.verbose,
            bridge=self.bridge(target, flags),
        )
        return Artifact(native, self.work / "interface.pyi", spec, target.tag(p.abi3))


@contextmanager
def build_dir(
    project: Project,
    *,
    verbose: bool = False,
    release: bool = True,
    strip: bool = False,
    offline: bool = False,
    incremental: bool = False,
) -> Iterator[Build]:
    if incremental and not release and os.environ.get("FIBRIN_KEEP_BUILD") != "1":
        from .development import development_dir

        with development_dir(project, verbose, strip, offline) as build:
            yield build
        return
    work = Path(tempfile.mkdtemp(dir=cache_dir(), prefix="work-"))
    try:
        yield Build(project, work, verbose, release, strip, offline)
    finally:
        if os.environ.get("FIBRIN_KEEP_BUILD") == "1":
            print(f"Fibrin kept build directory {work}", file=sys.stderr)
        else:
            shutil.rmtree(work)
